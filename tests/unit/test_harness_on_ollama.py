"""Ollama is asked for the harness's model at the start of every kind of run, before the run
installs, copies, writes or pays for anything: a name it does not have, a server that is not
there and a model that cannot call tools end the run with the words to type. What Ollama would
serve starts. Its answers are stand-ins of what 0.40 sends: no test reaches one."""

from __future__ import annotations

import contextlib
from functools import partial
from typing import TYPE_CHECKING, Any

import httpx
import pytest
import typer

from iterate import cli as cli_module
from iterate import userconfig
from iterate.adapters.compute.local import LocalExecutor
from iterate.config import Settings
from iterate.core import evals, operating
from iterate.core.agent_loop import run_supervised
from iterate.core.memory import InMemoryMemory
from iterate.core.orchestrator import Orchestrator
from iterate.core.proposer import ProposerError
from iterate.core.supervisor import SupervisorError
from iterate.core.terminator import MaxIterations
from iterate.llm import factory
from iterate.schemas.llm import ChatResponse
from tests.unit import test_agent_loop as loops
from tests.unit.evals_fixtures import leavers
from tests.unit.test_cli_run import _stub_run_supervised
from tests.unit.test_evals_pause import _pause
from tests.unit.test_harness_start_check import (  # noqa: F401
    _KINDS,
    _args,
    _files,
    _nothing_named_outside_the_test,
    _refused,
    _run,
    _settings_read_afresh,
    _started,
)

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.unit

_AT = "http://localhost:11434"
# Taken before the fixture that keeps every test off a real server puts its own in place.
_REAL_SHOW, _REAL_TAGS = factory._ollama_show, factory._ollama_tags
_TOOLS, _NO_TOOLS = ["completion", "tools"], ["completion", "vision"]
_PULLED = {"gemma4:12b": _TOOLS, "gemma3:12b": _NO_TOOLS, "nomic-embed-text:latest": ["embedding"]}


def _ollama(
    monkeypatch: pytest.MonkeyPatch,
    pulled: dict[str, list[str] | None] | None = None,
    *,
    cloud: tuple[str, ...] = (),
    down: bool = False,
    lists_what_they_can: bool = True,
) -> list[str]:
    """An Ollama that has pulled these models and reaches these cloud ones. Returns the names
    it is asked about."""
    asked: list[str] = []
    has = _PULLED if pulled is None else pulled

    def show(host: str, model: str, timeout: float) -> dict[str, Any]:
        asked.append(model)
        if down:
            raise httpx.ConnectError("refused")
        wanted = (model.lower(), f"{model}:latest".lower())
        if (found := next((n for n in has if n.lower() in wanted), None)) is None:
            if model in cloud:
                return {"capabilities": _TOOLS}
            request = httpx.Request("POST", f"{host}/api/show")
            answer = httpx.Response(404, json={"error": f"model '{model}' not found"})
            raise httpx.HTTPStatusError("404", request=request, response=answer)
        return {} if has[found] is None else {"capabilities": has[found]}

    def tags(host: str, timeout: float) -> list[dict[str, Any]]:
        if down:
            raise httpx.ConnectError("refused")
        rows = [{"name": n, "model": n, "capabilities": c} for n, c in has.items()]
        return rows if lists_what_they_can else [{"name": row["name"]} for row in rows]

    monkeypatch.setattr(factory, "_ollama_show", show)
    monkeypatch.setattr(factory, "_ollama_tags", tags)
    monkeypatch.setattr(factory, "_ollama_models", lambda h, t: [e["name"] for e in tags(h, t)])
    return asked


@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize(
    ("model", "server", "why"),
    [
        (
            "gemma4:12",
            {},
            f"Ollama at {_AT} has no model gemma4:12 (from --model). Did you mean gemma4:12b? "
            "Pass --model gemma4:12b, or run `ollama pull gemma4:12`",
        ),
        (
            "gemma4:12b",
            {"down": True},
            f"no Ollama server answers at {_AT} (ConnectError), and it runs the loop. Open the "
            "Ollama app (https://ollama.com/download) or run `ollama serve`, then start again. "
            "For a company's model: `iterate setup`",
        ),
        (
            "gemma3:12b",
            {},
            "gemma3:12b (from --model) cannot call tools, as Ollama says, and the model that runs "
            "the loop has to. It has gemma4:12b: pass --model gemma4:12b",
        ),
    ],
    ids=["mistyped", "no server", "no tools"],
)
def test_what_ollama_cannot_run_ends_a_run_before_it_starts_anything(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
    model: str,
    server: dict[str, Any],
    why: str,
) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "gsk-target")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-target")
    args = _args(kind, tmp_path)
    _ollama(monkeypatch, **server)
    started = _started(monkeypatch)
    before = _files(tmp_path)

    assert _refused(_run(*args, "--backend", "ollama", "--model", model)) == why

    assert started == []
    assert _files(tmp_path) == before


@pytest.mark.parametrize(
    ("model", "server"),
    [
        ("gemma4:12b", {}),
        ("Gemma4:12B", {}),
        ("tools", {"pulled": {"tools:latest": _TOOLS}}),
        ("gemma4:cloud", {"cloud": ("gemma4:cloud",)}),
        ("gemma4:12b", {"pulled": {"gemma4:12b": None}}),
    ],
    ids=[
        "pulled",
        "another case",
        "no tag",
        "a cloud model nobody pulled",
        "says nothing of tools",
    ],
)
def test_what_ollama_serves_starts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model: str, server: dict[str, Any]
) -> None:
    asked = _ollama(monkeypatch, **server)
    ran = _stub_run_supervised(monkeypatch)

    result = _run(*_args("table", tmp_path), "--backend", "ollama", "--model", model)

    assert result.exit_code == 0, result.output
    assert ran["harness"]["model"] == model
    assert asked == [model]


def _http(status: int, error: str | None = None) -> httpx.HTTPStatusError:
    request = httpx.Request("POST", f"{_AT}/api/show")
    answer = httpx.Response(status, json=None if error is None else {"error": error})
    return httpx.HTTPStatusError("no", request=request, response=answer)


def _answers(
    monkeypatch: pytest.MonkeyPatch, *, show: Any, tags: Any = ("gemma4:12b",)
) -> list[str]:
    """An Ollama that answers each question with this, or raises it. Returns the questions."""
    asked: list[str] = []

    def reply(question: str, given: Any) -> Any:
        asked.append(question)
        if isinstance(given, Exception):
            raise given
        return given

    monkeypatch.setattr(factory, "_ollama_show", lambda h, m, t: reply(f"show {m}", show))
    rows = tags if isinstance(tags, Exception) else [{"name": name} for name in tags]
    monkeypatch.setattr(factory, "_ollama_tags", lambda h, t: reply("tags", rows))
    monkeypatch.setattr(
        factory, "_ollama_models", lambda h, t: [row["name"] for row in factory._ollama_tags(h, t)]
    )
    return asked


def _harness(model: str = "gemma4:12b", address: str = _AT) -> str | None:
    return factory.harness_refusal(
        "ollama", model=model, base_url=address, api_key=None, named_by="from --model"
    )


def _under_test(model: str = "gemma4:12b", address: str = _AT) -> str | None:
    return factory.ollama_refusal(factory.Provider(name="ollama", base_url=address), model)


_ROLES = pytest.mark.parametrize("asked_of", [_harness, _under_test], ids=["loop", "under test"])


@pytest.mark.parametrize("status", [401, 403])
@_ROLES
def test_a_cloud_model_nobody_is_signed_in_for_is_not_to_be_pulled(
    monkeypatch: pytest.MonkeyPatch, asked_of: Any, status: int
) -> None:
    _answers(monkeypatch, show=_http(status))
    assert asked_of("gemma4:cloud") == (
        f"Ollama at {_AT} does not let you use gemma4:cloud. Sign in with `ollama signin`, or "
        "name a model you have pulled"
    )


@pytest.mark.parametrize("status", [401, 403])
def test_an_address_that_turns_every_question_away_is_no_sign_in_of_ollama_s(
    monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    _answers(monkeypatch, show=_http(status), tags=_http(status))
    assert _harness(address="https://ollama.mybox.dev") == (
        f"https://ollama.mybox.dev turned iterate away (HTTP {status}). A proxy in front of Ollama "
        "has to let this machine in and send Ollama the host name localhost"
    )


def test_a_server_that_is_not_ollama_is_said_to_be_there(monkeypatch: pytest.MonkeyPatch) -> None:
    _answers(monkeypatch, show=_http(404), tags=_http(404))
    assert _harness() == (
        f"{_AT} answers, but not as Ollama does (HTTP 404). Set OLLAMA_HOST or --base-url to where "
        "Ollama is, or pass --backend openai-compatible for a server that speaks OpenAI's API"
    )


@pytest.mark.parametrize("name", ["ConnectError", "ConnectTimeout"])
@_ROLES
def test_an_address_nobody_answers_at_is_asked_once(
    monkeypatch: pytest.MonkeyPatch, asked_of: Any, name: str
) -> None:
    asked = _answers(monkeypatch, show=getattr(httpx, name)("gone"))
    assert str(asked_of()).startswith(f"no Ollama server answers at {_AT} ({name})")
    assert asked == ["show gemma4:12b"]


def test_where_nobody_named_a_model_a_dead_address_is_not_asked_for_another(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked = _answers(monkeypatch, show=httpx.ConnectTimeout("gone"))
    refused = _refused(_run(*_args("table", tmp_path)))
    assert refused.startswith(f"no Ollama server answers at {_AT}")
    assert asked == ["show qwen3:14b"]


@pytest.mark.parametrize("busy_at", ["show", "tags"])
@_ROLES
def test_a_server_that_is_there_and_busy_is_not_refused(
    monkeypatch: pytest.MonkeyPatch, asked_of: Any, busy_at: str
) -> None:
    slow = httpx.ReadTimeout("slow")
    if busy_at == "show":
        asked = _answers(monkeypatch, show=slow)
    else:
        asked = _answers(monkeypatch, show=_http(500), tags=slow)
    assert asked_of("gemma4:cloud") is None
    assert len(asked) == (1 if busy_at == "show" else 2)


@_ROLES
def test_what_ollama_says_of_a_model_it_will_not_serve_is_passed_on(
    monkeypatch: pytest.MonkeyPatch, asked_of: Any
) -> None:
    _answers(monkeypatch, show=_http(410, "old:cloud was retired, use new:cloud"))
    assert asked_of("old:cloud") == (
        f"Ollama at {_AT} cannot answer for old:cloud: old:cloud was retired, use new:cloud"
    )


@pytest.mark.parametrize(
    ("model", "offers"),
    [
        ("gemma3:12b", "It has gemma4:12b: pass --model gemma4:12b"),
        ("gemma3:12", "It has gemma4:12b: pass --model gemma4:12b"),
        ("nomic-embed-txt", "It has gemma4:12b: pass --model gemma4:12b"),
        ("gemma4:12", "Did you mean gemma4:12b? Pass --model gemma4:12b"),
    ],
)
def test_a_list_that_says_nothing_of_tools_offers_no_model_without_them(
    monkeypatch: pytest.MonkeyPatch, model: str, offers: str
) -> None:
    _ollama(monkeypatch, lists_what_they_can=False)
    assert offers in str(_harness(model))


def test_a_server_that_never_says_what_a_model_can_do_has_its_models_offered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _ollama(monkeypatch, {"gemma4:12b": None}, lists_what_they_can=False)
    assert "Did you mean gemma4:12b? Pass --model gemma4:12b" in str(_harness("gemma4:12"))


@pytest.mark.parametrize("model", ["Gemma4:12B", "gemma4:cloud"])
@_ROLES
def test_a_server_that_says_nothing_of_tools_serves_what_its_list_does_not_name(
    monkeypatch: pytest.MonkeyPatch, asked_of: Any, model: str
) -> None:
    _answers(monkeypatch, show={})
    assert asked_of(model) is None


@pytest.mark.parametrize(
    ("model", "named_by", "pulled", "ends"),
    [
        (
            "gpt-6-luna",
            "from --model",
            {"zephyr:7b": _TOOLS, "gemma4:12b": _TOOLS, "command-r:35b": None},
            "It has gemma4:12b, command-r:35b, zephyr:7b: pass --model gemma4:12b, or run "
            "`ollama pull gpt-6-luna`. A company's model needs --backend as well",
        ),
        (
            "gemma3:12",
            "saved by `iterate setup`",
            {"gemma3:12b": _NO_TOOLS, "qwen3:8b": _TOOLS},
            "It has qwen3:8b: pass one with --model, or run `ollama pull gemma3:12`. A company's "
            "model needs --backend as well",
        ),
        (
            "GEMMA4:12",
            "from ITERATE_MODEL",
            {"gemma4:12b": _TOOLS},
            "Did you mean gemma4:12b? Pass --model gemma4:12b, or run `ollama pull GEMMA4:12`",
        ),
        (
            "qwen3:14b",
            factory.NOBODY_NAMED,
            {},
            "Run `ollama pull qwen3:14b`, then start again",
        ),
    ],
)
def test_what_to_type_where_ollama_lacks_the_model(
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    named_by: str,
    pulled: dict[str, list[str] | None],
    ends: str,
) -> None:
    _ollama(monkeypatch, pulled)
    said = factory.harness_refusal(
        "ollama", model=model, base_url=_AT, api_key=None, named_by=named_by
    )
    assert said == f"Ollama at {_AT} has no model {model} ({named_by}). {ends}"


def test_with_no_model_that_calls_tools_the_tested_one_is_named(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _ollama(monkeypatch, {"gemma3:12b": _NO_TOOLS})
    assert str(_harness("gemma3:12b")).endswith(
        "Run `ollama pull gemma4:12b` and pass --model gemma4:12b"
    )


@pytest.mark.parametrize("model", ["gemma4:12b", "mine"])
@_ROLES
def test_a_model_on_the_list_starts_where_the_first_question_breaks(
    monkeypatch: pytest.MonkeyPatch, asked_of: Any, model: str
) -> None:
    _answers(monkeypatch, show=_http(500, "broke"), tags=("gemma4:12b", "mine:latest"))
    assert asked_of(model) is None


@pytest.mark.parametrize("ask", ["show", "tags"])
def test_a_dead_address_is_given_up_after_three_seconds(
    monkeypatch: pytest.MonkeyPatch, ask: str
) -> None:
    waits: list[httpx.Timeout] = []

    def call(url: str, *, timeout: httpx.Timeout, **kwargs: Any) -> Any:
        waits.append(timeout)
        raise httpx.ConnectTimeout("gone")

    monkeypatch.setattr(httpx, "post", call)
    monkeypatch.setattr(httpx, "get", call)
    with pytest.raises(httpx.ConnectTimeout):
        _REAL_SHOW(_AT, "m", 5.0) if ask == "show" else _REAL_TAGS(_AT, 5.0)
    assert (waits[0].connect, waits[0].read) == (3.0, 5.0)


@pytest.mark.parametrize("address", [f"{_AT}/v1", f"{_AT}/v1/"])
def test_the_openai_door_of_a_server_is_no_address_of_ollama(
    monkeypatch: pytest.MonkeyPatch, address: str
) -> None:
    asked = _ollama(monkeypatch)
    assert _harness(address=address) == (
        f"{_AT}/v1 is the OpenAI-compatible door of a server, and Ollama is called at its own "
        "address. Drop the /v1, or pass --backend openai-compatible for a server that speaks "
        "OpenAI's API"
    )
    assert asked == []


def test_a_base_url_is_read_as_ollama_host_is(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ollama(monkeypatch)
    ran = _stub_run_supervised(monkeypatch)
    named = ("--model", "gemma4:12b", "--base-url", "0.0.0.0:11434")
    result = _run(*_args("table", tmp_path), "--backend", "ollama", *named)
    assert result.exit_code == 0, result.output
    assert ran["harness"]["base_url"] == "http://127.0.0.1:11434"


def test_an_ipv6_address_is_shown_with_its_brackets() -> None:
    assert factory.shown("http://[::1]:11434/") == "http://[::1]:11434"


def test_a_company_s_address_is_not_asked_as_if_it_were_ollama(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked = _ollama(monkeypatch)
    assert _harness("gpt-6-luna", "https://api.openai.com/v1") == (
        "https://api.openai.com/v1 is openai's address, not an Ollama server. Pass --backend openai "
        "to run the loop there, and to tune a prompt for it --target-backend openai --target-model "
        "gpt-6-luna"
    )
    assert asked == []


@pytest.mark.parametrize("address", [None, _AT])
def test_no_company_s_list_is_read_for_a_model_on_ollama(
    monkeypatch: pytest.MonkeyPatch, address: str | None
) -> None:
    def company(*args: Any) -> Any:
        raise AssertionError("a company was asked")

    asked = _ollama(monkeypatch)
    said = factory.harness_refusal(
        "ollama", model="gemma4:12b", base_url=address, api_key="sk", lister=company
    )
    assert said is None
    assert asked == ["gemma4:12b"]


@pytest.mark.parametrize(
    ("saved", "env", "whose", "needs_a_backend"),
    [
        ("gema4:12b", None, "gema4:12b (saved by `iterate setup`)", True),
        (None, "openai/gpt-oss-120b", "openai/gpt-oss-120b (from ITERATE_MODEL)", True),
        (None, None, "qwen3:14b (the default, as no model was named)", False),
        (None, "qwen3:14b", "qwen3:14b (the default, as no model was named)", False),
        (None, " ", "qwen3:14b (the default, as no model was named)", False),
    ],
)
def test_the_refusal_says_where_the_name_came_from(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    saved: str | None,
    env: str | None,
    whose: str,
    needs_a_backend: bool,
) -> None:
    if env is not None:
        monkeypatch.setenv("ITERATE_MODEL", env)
    userconfig.save_user_config({"backend": "ollama"} | ({"model": saved} if saved else {}))
    _ollama(monkeypatch, {"llama3.2:3b": _TOOLS})
    started = _started(monkeypatch)

    refused = _refused(_run(*_args("table", tmp_path)))

    assert refused.startswith(f"Ollama at {_AT} has no model {whose}. ")
    assert refused.endswith("A company's model needs --backend as well") is needs_a_backend
    assert started == []


@pytest.mark.parametrize("env", [None, "qwen3:14b", ""])
def test_with_no_model_named_the_tested_one_runs_where_the_default_is_not_pulled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, env: str | None
) -> None:
    if env is not None:
        monkeypatch.setenv("ITERATE_MODEL", env)
    _ollama(monkeypatch)
    ran = _stub_run_supervised(monkeypatch)

    result = _run(*_args("table", tmp_path))

    assert result.exit_code == 0, result.output
    assert ran["harness"]["model"] == "gemma4:12b"
    said = " ".join(result.output.split())
    assert "Ollama does not have qwen3:14b, so gemma4:12b runs the loop" in said


def test_a_blank_iterate_model_runs_the_default_where_it_is_pulled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ITERATE_MODEL", "")
    _ollama(monkeypatch, {"qwen3:14b": _TOOLS, "gemma4:12b": _TOOLS})
    ran = _stub_run_supervised(monkeypatch)
    result = _run(*_args("table", tmp_path))
    assert result.exit_code == 0, result.output
    assert ran["harness"]["model"] == "qwen3:14b"
    assert "no model was named" not in result.output


@pytest.mark.parametrize("where", ["flag", "saved", "env"])
def test_a_model_somebody_named_is_never_swapped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, where: str
) -> None:
    if where == "env":
        monkeypatch.setenv("ITERATE_MODEL", "llama9:70b")
    saved = {"model": "llama9:70b"} if where == "saved" else {}
    userconfig.save_user_config({"backend": "ollama"} | saved)
    _ollama(monkeypatch)
    started = _started(monkeypatch)
    flag = ("--model", "llama9:70b") if where == "flag" else ()
    refused = _refused(_run(*_args("table", tmp_path), *flag))
    assert refused.startswith(f"Ollama at {_AT} has no model llama9:70b (")
    assert started == []


@pytest.mark.parametrize("flag", [True, False])
def test_ollama_is_asked_at_the_address_the_run_will_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flag: bool
) -> None:
    hosts: list[str] = []

    def show(host: str, model: str, timeout: float) -> dict[str, Any]:
        hosts.append(host)
        return {"capabilities": _TOOLS}

    monkeypatch.setattr(factory, "_ollama_show", show)
    if not flag:
        monkeypatch.setenv("OLLAMA_HOST", "gpu:9000")
    ran = _stub_run_supervised(monkeypatch)
    at = ("--base-url", "http://gpu:9000") if flag else ()
    named = ("--backend", "ollama", "--model", "gemma4:12b")
    result = _run(*_args("table", tmp_path), *named, *at)
    assert result.exit_code == 0, result.output
    assert hosts == ["http://gpu:9000"]
    assert ran["harness"]["base_url"] == ("http://gpu:9000" if flag else None)


def test_the_model_under_test_is_told_the_closest_name_too(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _ollama(monkeypatch, cloud=("gemma4:cloud",))
    at = factory.Provider(name="ollama", base_url=_AT)
    assert factory.ollama_refusal(at, "gemma4:cloud") is None
    assert factory.ollama_refusal(at, "gemma3:12b") is None
    assert str(factory.ollama_refusal(at, "gema4:12b")).startswith(
        f"Ollama at {_AT} has no model gema4:12b: did you mean gemma4:12b? Pass --target-model "
        "gemma4:12b, or `ollama pull gema4:12b`, or pass --target-backend"
    )


@pytest.mark.parametrize(
    ("given", "read"),
    [
        ("0.0.0.0:11434", "http://127.0.0.1:11434"),
        (" 0.0.0.0:11434 ", "http://127.0.0.1:11434"),
        ("127.0.0.1", "http://127.0.0.1:11434"),
        (":9000", "http://127.0.0.1:9000"),
        ("gpu-box:9000/", "http://gpu-box:9000"),
        ("gpu-box/ollama", "http://gpu-box:11434/ollama"),
        ("[::1]:9000", "http://[::1]:9000"),
        ("[::1]", "http://[::1]:11434"),
        ("::1", "http://[::1]:11434"),
        ("[::]:11434", "http://127.0.0.1:11434"),
        ("'0.0.0.0'", "http://127.0.0.1:11434"),
        ("", "http://localhost:11434"),
        ("https://ollama.example.com", "https://ollama.example.com"),
        ("http://[::]:11434", "http://127.0.0.1:11434"),
        ("http://0.0.0.0:11434/", "http://127.0.0.1:11434"),
        ("http://me:secret@box:11434", "http://me:secret@box:11434"),
        ("http://localhost:11434", "http://localhost:11434"),
    ],
)
def test_ollama_host_is_read_as_ollama_reads_it(
    monkeypatch: pytest.MonkeyPatch, given: str, read: str
) -> None:
    monkeypatch.setenv("OLLAMA_HOST", given)
    assert Settings(_env_file=None).ollama_host == read


# ─── a model that gives no answer at all ─────────────────────────────────


class _Fails:
    """A model whose first calls fail."""

    model = "gemma4:12b"

    def __init__(self, times: int) -> None:
        self.left, self.asked = times, 0

    def chat(self, *args: Any, **kwargs: Any) -> ChatResponse:
        self.asked += 1
        if self.asked <= self.left:
            request = httpx.Request("POST", f"{_AT}/api/chat")
            said = {"error": "llama-server reported out-of-memory during startup: exit status 1"}
            answer = httpx.Response(500, json=said, request=request)
            raise httpx.HTTPStatusError("500", request=request, response=answer)
        return ChatResponse(model=self.model, content="ok")


def _builder(client: Any) -> Any:
    tally = operating.OperatingTally(operating.Harness.of("ollama", client.model, None))
    return cli_module._Builder(
        operating.RoleClient(client, operating.EVAL_BUILDER, tally), tally, None
    )


@pytest.mark.eval_builder
def test_a_model_that_fails_twice_ends_the_run_before_the_question() -> None:
    client = _Fails(99)
    paused = _pause(leavers(), "yes", builder=_builder(client))
    assert (paused.exit_code, paused.judge, client.asked) == (2, None, 2)
    assert "yes to start" not in paused.output
    assert (
        "gemma4:12b runs the loop and gave no answer, asked twice (HTTPStatusError: llama-server "
        "reported out-of-memory during startup: exit status 1). No run started. Name another model "
        "with --model, or put that right and start again"
    ) in " ".join(paused.output.split())


@pytest.mark.eval_builder
def test_one_bad_moment_ends_no_run() -> None:
    paused = _pause(leavers(), "yes", builder=_builder(_Fails(1)))
    assert paused.judge is not None
    assert paused.judge.evals == evals.by_code(leavers())
    assert "the Eval Builder stopped after 0 s, 2 calls, " in paused.output


@pytest.mark.eval_builder
def test_a_model_that_answered_once_ends_no_run_when_it_fails_later() -> None:
    model = _Scripted("ok", _SILENT)
    paused = _pause(leavers(), "yes", builder=_builder(model))
    assert model.asked > 1
    assert paused.judge is not None
    assert paused.judge.evals == evals.by_code(leavers())


@pytest.mark.eval_builder
def test_no_names_the_question_iterate_asked_by_itself_among_the_calls() -> None:
    builder = _builder(_Fails(1))
    _pause(leavers(), "no", builder=builder)
    with cli_module.console.capture() as said:
        builder.no_run()
    assert "The Eval Builder made 2 calls" in said.get()


def test_a_model_found_silent_at_the_question_ends_the_run_there(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def silent(self: Any, said: str) -> bool:
        raise typer.BadParameter("it gave no answer")

    monkeypatch.setattr(cli_module._Pause, "_answer", silent)
    paused = _pause(leavers(), "start over", "yes")
    assert (paused.exit_code, paused.judge) == (2, None)
    assert paused.output.count("yes to start, no to stop") == 1


_SILENT = ConnectionError("gone")


class _Scripted:
    """A model that answers each call with the next of these, and with the last for good."""

    model = "gemma4:12b"

    def __init__(self, *replies: Any) -> None:
        self.replies, self.asked = list(replies), 0

    def chat(self, *args: Any, **kwargs: Any) -> ChatResponse:
        reply = self.replies[min(self.asked, len(self.replies) - 1)]
        self.asked += 1
        if isinstance(reply, Exception):
            raise reply
        return ChatResponse(model=self.model, content=reply)


def _counted(model: _Scripted) -> tuple[operating.RoleClient, operating.OperatingTally]:
    tally = operating.OperatingTally(operating.Harness.of("ollama", model.model, None))
    return operating.RoleClient(model, operating.SUPERVISOR, tally), tally


@pytest.mark.parametrize(
    ("replies", "never"),
    [([], False), ([_SILENT], True), ([_SILENT, "ok"], False), ([_SILENT, _SILENT], True)],
)
def test_a_model_never_answered_when_every_call_to_it_failed(
    replies: list[Any], never: bool
) -> None:
    client, tally = _counted(_Scripted(*replies))
    for _ in replies:
        with contextlib.suppress(Exception):
            client.chat([])
    assert tally.never_answered() is never


@pytest.mark.parametrize(
    ("replies", "silent", "asked"),
    [
        ([_SILENT, _SILENT], True, 2),
        ([_SILENT, "ok"], False, 2),
        (["ok", _SILENT], False, 1),
    ],
    ids=["never", "to the small question", "before"],
)
def test_a_silent_model_fails_the_smallest_question_too(
    replies: list[Any], silent: bool, asked: int
) -> None:
    client, tally = _counted(_Scripted(*replies))
    with contextlib.suppress(Exception):
        client.chat([])
    assert operating.silent(client, tally) is silent
    assert client.inner.asked == asked  # type: ignore[attr-defined]


class _AsksEachTry:
    """The agent that plans a try, as the --spec loop and the other one call it. ``asks``: how
    often it asks before it gives a try up."""

    def __init__(self, client: Any, asks: int) -> None:
        self.client, self.asks, self.tries = client, asks, 0

    def _ask(self, error: type[Exception]) -> None:
        self.tries += 1
        for _ in range(self.asks):
            try:
                self.client.chat([])
            except Exception:
                continue
            break
        raise error("no plan")

    def propose(self, **given: Any) -> Any:
        self._ask(ProposerError)

    def decide(self, **given: Any) -> Any:
        self._ask(SupervisorError)


def _spec_loop(asks: _AsksEachTry, silent: Any) -> Any:
    return Orchestrator(
        loops._FakeTarget(),  # type: ignore[arg-type]
        asks,  # type: ignore[arg-type]
        LocalExecutor(),
        MaxIterations(4),
        InMemoryMemory(),
        data_summary="d",
        baseline_model="base",
        silent=silent,
    ).run()


def _code_loop(asks: _AsksEachTry, silent: Any) -> Any:
    return run_supervised(
        target=loops._FakeTarget(),  # type: ignore[arg-type]
        dataset=object(),  # type: ignore[arg-type]
        supervisor=asks,  # type: ignore[arg-type]
        make_coder=lambda: None,  # type: ignore[arg-type,return-value]
        terminator=MaxIterations(4),
        memory=InMemoryMemory(),
        data_summary="d",
        silent=silent,
    )


@pytest.mark.parametrize(
    ("loop", "asks", "replies", "tries"),
    [
        (_code_loop, 2, [_SILENT], 1),
        (_code_loop, 2, [_SILENT, _SILENT, "ok", _SILENT], 4),
        (_spec_loop, 1, [_SILENT], 1),
        (_spec_loop, 1, [_SILENT, "ok", _SILENT], 4),
    ],
    ids=["silent", "answers the small one", "--spec, silent", "--spec, answers the small one"],
)
def test_a_run_whose_model_never_answers_ends_and_one_bad_moment_ends_none(
    loop: Any, asks: int, replies: list[Any], tries: int
) -> None:
    client, tally = _counted(_Scripted(*replies))
    agent = _AsksEachTry(client, asks)
    result = loop(agent, partial(operating.silent, client, tally))
    assert agent.tries == tries
    assert result.stopped_because == ("max_iterations" if tries == 4 else "no_answer")
    assert result.history == []


@pytest.mark.parametrize("lane", [(), ("--spec",)], ids=["code", "--spec"])
def test_a_command_whose_model_never_answers_exits_with_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lane: tuple[str, ...]
) -> None:
    _ollama(monkeypatch)
    model = _Scripted(_SILENT)
    monkeypatch.setattr(factory, "build_client", lambda *args, **kwargs: model)
    monkeypatch.chdir(tmp_path)

    alone = ("--no-research", "--no-critique", "--max-iterations", "3")
    result = _run(*_args("table", tmp_path), "--model", "gemma4:12b", *alone, *lane)

    said = " ".join(result.output.split())
    assert result.exit_code == 1, result.output
    assert "stopped: no_answer" in said
    assert (
        "the model that runs the loop never answered, so nothing was tried. Name another model "
        "with --model, or put that right and start again."
    ) in said
    assert model.asked == (2 if lane else 3)
