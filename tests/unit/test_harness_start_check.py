"""The harness's key and model are asked about once at the start of every kind of run,
before the run installs, links, writes or pays for anything of its own; a backend with no
default model is refused until one is named; and `iterate setup` asks for it. The
providers' lists are stand-ins: no test reaches one."""

from __future__ import annotations

import json
import logging
import socket
import sys
import threading
from datetime import date
from http.server import BaseHTTPRequestHandler
from socketserver import TCPServer
from typing import TYPE_CHECKING, Any

import httpx
import pytest
import typer
from typer.testing import CliRunner

from iterate import cli as cli_module
from iterate import userconfig
from iterate.cli import app
from iterate.config import get_settings
from iterate.llm import factory
from tests.unit.image_fixtures import class_tree, stub_image_run, watch_install_and_link
from tests.unit.test_cli_run import (
    _PROVIDER_KEYS,
    _plain,
    _ProbeClient,
    _prompt_run,
    _stub_run_supervised,
    _write_tiny_csv,
)
from tests.unit.test_cli_run_images import _csv
from tests.unit.test_cli_settings import _serve_openai
from tests.unit.test_setup_gcp import _Terminal

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

pytestmark = pytest.mark.unit

# Error panels wrap at the terminal width, which can split a phrase a test looks for.
runner = CliRunner(env={"COLUMNS": "1000"})
# As the module built it, before the suite's guard stops every list.
_LIST_MODELS = factory._list_models
_BUILD_CLIENT = factory.build_client

_HARNESS = ["--backend", "openai", "--model", "gpt-6-luna", "--api-key", "sk-harness"]
_OTHERS = [name for name in factory.harness_backends() if name != "ollama"]
_PROMPT = ["--task", "say whether the customer churns"]
_KINDS: dict[str, list[str]] = {
    "table": [],
    "spec": ["--spec"],
    "image-folder": [],
    "image-csv": [],
    "prompt": [*_PROMPT, "--target-backend", "groq", "--target-model", "openai/gpt-oss-20b"],
    "prompt-that-picks": [*_PROMPT, "--target-backend", "groq", "--tuning-budget", "1"],
    "prompt-on-claude": [
        *_PROMPT,
        *["--target-backend", "anthropic", "--target-model", "claude-haiku-5-5", "--install"],
    ],
}


@pytest.fixture(autouse=True)
def _nothing_named_outside_the_test(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """No key, model or address from the shell, and no .env but the test's own."""
    for name in (*_PROVIDER_KEYS, "ITERATE_MODEL", "ITERATE_BACKEND_URL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)


@pytest.fixture(autouse=True)
def _settings_read_afresh() -> Iterator[None]:
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


class _StatusError(Exception):
    """A provider's error, with the status, the code and the body its library puts on it."""

    def __init__(self, status: int, code: str | None = None, message: str = "") -> None:
        super().__init__(f"status {status}")
        self.status_code = status
        self.code = code
        self.body = {"message": message, "code": code}


_OTHER_REGION = _StatusError(401, "incorrect_hostname", "Make your request to eu.api.openai.com.")


Asked = list[tuple[str, str | None, str | None]]


def _lists(
    monkeypatch: pytest.MonkeyPatch,
    *served: str | factory.Listed,
    fails: Exception | None = None,
    then: list[str] | None = None,
) -> Asked:
    """What a company's free list answers, nothing served being an answer with no list in
    it. Returns who was asked, with which key and for which model; ``then`` notes each ask
    among a run's other events."""
    asked: Asked = []

    def listed(provider: factory.Provider, timeout: float, model: str | None) -> list[Any] | None:
        asked.append((provider.name, provider.api_key, model))
        if then is not None:
            then.append("asked")
        if fails is not None:
            raise fails
        return list(served) or None

    monkeypatch.setattr(factory, "_list_models", listed)
    return asked


def _started(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """What a run starts once its first refusals are past: an install, a folder's link, a
    client, another provider's list, a price page."""
    events = watch_install_and_link(monkeypatch)
    for path in (
        "iterate.cli._ensure_anthropic",
        "iterate.llm.factory.build_client",
        "iterate.llm.factory.build_target_client",
        "iterate.llm.factory._claude_serves",
        "iterate.core.api_prices.read",
        "iterate.core.prices._start_refresh",
    ):
        monkeypatch.setattr(path, lambda *a, _path=path, **kw: events.append(_path))
    return events


def _files(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def _args(kind: str, root: Path) -> list[str]:
    """A run of each kind with all it needs but a harness."""
    if kind == "image-folder":
        return ["--data", str(class_tree(root / "pets"))]
    if kind == "image-csv":
        csv = _csv(root / "flat", ["cat", "dog"] * 10)
        return ["--data", str(csv), "--target", "label", "--metric", "accuracy"]
    _write_tiny_csv(root / "t.csv")
    return ["--data", str(root / "t.csv"), "--target", "churn", "--metric", "f1", *_KINDS[kind]]


def _run(*args: str) -> Any:
    get_settings.cache_clear()
    return runner.invoke(app, ["run", *args, "--plain"])


def _refused(result: Any) -> str:
    assert result.exit_code == 2, result.output
    said = _plain(result.output)
    assert "Traceback" not in said
    return said.split("Invalid value: ", 1)[1]


# ─── the key and the model, on every kind of run ─────────────────────────


@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize(
    ("answer", "why"),
    [
        pytest.param(
            {"fails": _StatusError(401)},
            "api.openai.com refused the openai key from --api-key. Check the key, or pass "
            "another with --api-key",
            id="a-refused-key",
        ),
        pytest.param(
            {"fails": _OTHER_REGION},
            "api.openai.com is not the address for the openai key from --api-key. It says: Make "
            "your request to eu.api.openai.com. Pass that address with --base-url, https:// "
            "before it and /v1 after it",
            id="a-key-of-another-region",
        ),
        pytest.param(
            {"served": ("gpt-6.2", "gpt-7-luna")},
            "openai's model list has no gpt-6-luna for this key. It has: gpt-6.2, gpt-7-luna",
            id="a-model-not-listed",
        ),
        pytest.param(
            {"served": (factory.Listed("gpt-6-luna", shutdown=date(2026, 12, 11)), "gpt-6.2")},
            "openai shut gpt-6-luna down on 2026-12-11, as its model list says. It has: gpt-6.2",
            id="a-model-shut-down",
        ),
    ],
)
def test_what_the_harness_cannot_run_on_ends_a_run_before_it_starts_anything(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str, answer: dict[str, Any], why: str
) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "gsk-target")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-target")
    userconfig.save_user_config({"backend": "ollama", "model": "gemma4:12b"})
    (tmp_path / ".iterate").mkdir()
    (tmp_path / ".iterate" / "memory.db").write_bytes(b"the run before")
    args = _args(kind, tmp_path)
    asked = _lists(monkeypatch, *answer.get("served", ()), fails=answer.get("fails"))
    started = _started(monkeypatch)
    before = _files(tmp_path)

    assert _refused(_run(*args, *_HARNESS, "--fresh")) == why

    assert asked == [("openai", "sk-harness", "gpt-6-luna")]
    assert started == []
    assert _files(tmp_path) == before


@pytest.mark.parametrize(
    ("model", "served", "fails"),
    [
        ("gpt-6-luna", ["gpt-6-luna"], None),
        ("gpt-5.6", ["gpt-5.6-sol"], None),
        ("gpt-6-luna", [], None),
        ("gpt-6-luna", [], _StatusError(401, "missing_scope")),
        ("gpt-6-luna", [], _StatusError(403)),
        ("gpt-6-luna", [], _StatusError(500)),
        ("gpt-6-luna", [], TimeoutError("slow")),
    ],
    ids=["listed", "an alias", "no list", "may not list", "403", "500", "slow"],
)
def test_a_run_goes_on_after_one_ask_when_the_model_is_served_or_the_list_cannot_be_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    served: list[str],
    fails: Exception | None,
) -> None:
    asked = _lists(monkeypatch, *served, fails=fails)
    ran = _stub_run_supervised(monkeypatch)

    result = _run(*_args("table", tmp_path), *_HARNESS, "--model", model)

    assert result.exit_code == 0, result.output
    assert ran["harness"]["model"] == model
    assert asked == [("openai", "sk-harness", model)]


def test_a_run_set_to_openais_eu_host_asks_and_calls_that_host_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    eu = "https://eu.api.openai.com/v1"
    monkeypatch.setenv("ITERATE_BACKEND_URL", eu)
    asked: list[str | None] = []

    def listed(provider: factory.Provider, timeout: float, model: str | None) -> list[str]:
        asked.append(provider.base_url)
        return ["gpt-6-luna"]

    monkeypatch.setattr(factory, "_list_models", listed)
    ran = _stub_run_supervised(monkeypatch)
    harness = ["--backend", "openai-compatible", "--model", "gpt-6-luna", "--api-key", "sk-eu"]

    result = _run(*_args("table", tmp_path), *harness)

    assert result.exit_code == 0, result.output
    assert asked == [eu]
    built_with = dict(ran["harness"])
    client = _BUILD_CLIENT(built_with.pop("backend"), **built_with)
    assert client._client.base_url == f"{eu}/"


def test_a_prompt_run_asks_for_the_harness_then_for_the_model_under_test_once_each(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked = _lists(monkeypatch, "gpt-6-luna", "openai/gpt-oss-20b")

    result, built = _prompt_run(
        tmp_path,
        monkeypatch,
        [*_HARNESS, "--target-backend", "groq", "--target-model", "openai/gpt-oss-20b"],
        env={"GROQ_API_KEY": "gsk-target"},
        probe_client=_ProbeClient(),
    )

    assert result.exit_code == 0, result.output
    assert built["model"] == "openai/gpt-oss-20b"
    assert asked == [
        ("openai", "sk-harness", "gpt-6-luna"),
        ("groq", "gsk-target", "openai/gpt-oss-20b"),
    ]


def test_a_key_of_another_region_for_the_model_under_test_names_its_own_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked = _lists(monkeypatch, fails=_OTHER_REGION)

    result, _ = _prompt_run(
        tmp_path,
        monkeypatch,
        ["--target-backend", "openai", "--target-model", "gpt-6-luna"],
        env={"OPENAI_API_KEY": "sk-target"},
    )

    assert _refused(result) == (
        "api.openai.com is not the address for the openai key from OPENAI_API_KEY. It says: "
        "Make your request to eu.api.openai.com. Pass that address with --target-base-url, "
        "https:// before it and /v1 after it"
    )
    assert asked == [("openai", "sk-target", "gpt-6-luna")]


def test_an_alias_under_test_is_called_and_counted_as_the_model_it_stands_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """OpenAI's docs have no page and no price for gpt-5.6, and a model whose page cannot
    be read is called as one that does not think."""
    _lists(monkeypatch, "gpt-5.6-sol")
    _serve_openai(monkeypatch)
    settings = []

    for model in ("gpt-5.6-sol", "gpt-5.6"):
        result, built = _prompt_run(
            tmp_path,
            monkeypatch,
            ["--target-backend", "openai", "--target-model", model],
            env={"OPENAI_API_KEY": "sk-target"},
            probe_client=_ProbeClient(),
        )
        assert result.exit_code == 0, result.output
        assert built["model"] == model
        said = " ".join(result.output.split())
        assert f"price of {model} on openai: $5 in and $30 out per million tokens" in said
        assert f"tuning spend: $0.00159 on openai {model}, 1 call," in said
        settings.append(built["settings"])

    assert settings[0].thinking == "disabled"
    assert settings[1] == settings[0]


@pytest.mark.parametrize(
    ("flag", "saved", "env", "source"),
    [
        ("sk-flag", "sk-saved", {"OPENAI_API_KEY": "sk-own"}, "--api-key"),
        (None, "sk-saved", {"OPENAI_API_KEY": "sk-own"}, "the saved config"),
        (
            None,
            None,
            {"OPENAI_API_KEY": "sk-own", "ITERATE_BACKEND_API_KEY": "sk-any"},
            "OPENAI_API_KEY",
        ),
        (None, None, {"ITERATE_BACKEND_API_KEY": "sk-any"}, "ITERATE_BACKEND_API_KEY"),
    ],
)
def test_a_refused_key_is_named_by_where_it_came_from(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    flag: str | None,
    saved: str | None,
    env: dict[str, str],
    source: str,
) -> None:
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    kept = {"backend": "openai", "model": "gpt-6-luna"} | ({"api_key": saved} if saved else {})
    userconfig.save_user_config(kept)
    asked = _lists(monkeypatch, fails=_StatusError(401))

    result = _run(*_args("table", tmp_path), *(["--api-key", flag] if flag else []))

    assert f"refused the openai key from {source}. Check the key" in _refused(result)
    key = flag or saved or next(iter(env.values()))
    assert asked == [("openai", key, "gpt-6-luna")]
    assert key not in result.output


@pytest.mark.parametrize(
    ("harness", "env", "who"),
    [
        (["openai", "--base-url", "http://gateway:4000/v1"], {}, []),
        (["vllm", "--base-url", "http://gpu:8000/v1"], {}, []),
        (["openai-compatible", "--base-url", "https://api.anthropic.com/v1/"], {}, []),
        (["openai-compatible", "--base-url", "https://api.groq.com/openai/v1"], {}, ["groq"]),
        (
            ["openai-compatible"],
            {"ITERATE_BACKEND_URL": "https://api.deepseek.com/v1"},
            ["deepseek"],
        ),
        (["openai-compatible"], {}, []),
    ],
)
def test_the_address_a_harness_is_called_at_says_who_is_asked(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    harness: list[str],
    env: dict[str, str],
    who: list[str],
) -> None:
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    asked = _lists(monkeypatch, "my-model")
    _stub_run_supervised(monkeypatch)

    result = _run(
        *_args("table", tmp_path), "--backend", *harness, "--model", "my-model", "--api-key", "k"
    )

    assert result.exit_code == 0, result.output
    assert asked == [(company, "k", "my-model") for company in who]


def test_a_401_from_the_installed_library_is_a_refusal_that_shows_no_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import openai

    asked: list[str] = []
    real = openai.OpenAI

    def handle(request: httpx.Request) -> httpx.Response:
        asked.append(str(request.url))
        body = {"error": {"message": "Incorrect API key provided: sk-harness", "code": "invalid"}}
        return httpx.Response(401, json=body, request=request)

    def built(**kwargs: Any) -> Any:
        return real(**kwargs, http_client=httpx.Client(transport=httpx.MockTransport(handle)))

    monkeypatch.setattr(openai, "OpenAI", built)
    monkeypatch.setattr(factory, "_list_models", _LIST_MODELS)

    result = _run(*_args("table", tmp_path), *_HARNESS)

    assert "refused the openai key from --api-key" in _refused(result)
    assert asked == ["https://api.openai.com/v1/models"]
    assert "sk-harness" not in result.output


def test_the_suites_guard_keeps_the_check_off_the_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    looked_up: list[str] = []

    def no_network(host: str, *args: Any, **kwargs: Any) -> Any:
        looked_up.append(host)
        raise OSError("no test reaches the network")

    monkeypatch.setattr(socket, "getaddrinfo", no_network)
    _stub_run_supervised(monkeypatch)

    assert _run(*_args("table", tmp_path), *_HARNESS).exit_code == 0
    assert looked_up == []


# ─── a folder the rules alone can link ───────────────────────────────────


def test_a_folder_the_rules_link_on_ollama_needs_no_key_and_asks_no_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked = _lists(monkeypatch)
    loop = stub_image_run(monkeypatch, tmp_path)
    monkeypatch.setattr("iterate.core.linker.Linker", lambda *a, **kw: pytest.fail("a Linker"))

    result = _run(*_args("image-folder", tmp_path))

    assert result.exit_code == 0, result.output
    assert len(loop) == 1
    assert asked == []


def test_on_a_company_the_folder_is_linked_after_the_one_ask(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    loop = stub_image_run(monkeypatch, tmp_path)
    events = watch_install_and_link(monkeypatch)
    _lists(monkeypatch, "gpt-6-luna", then=events)

    result = _run(*_args("image-folder", tmp_path), *_HARNESS, "--install")

    assert result.exit_code == 0, result.output
    assert len(loop) == 1
    assert events.count("asked") == 1
    assert events.index("asked") < events.index("link")
    assert events[0] == "asked"


def test_on_a_company_with_no_key_the_folder_is_refused_as_before(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked = _lists(monkeypatch)
    args = _args("image-folder", tmp_path)
    before = _files(tmp_path)

    refused = _refused(_run(*args, "--backend", "groq"))

    assert refused == (
        "backend 'groq' requires --api-key, or GROQ_API_KEY or ITERATE_BACKEND_API_KEY in the "
        "environment"
    )
    assert asked == []
    assert _files(tmp_path) == before


# ─── a backend with no default model ─────────────────────────────────────


@pytest.mark.parametrize("backend", _OTHERS)
def test_a_backend_with_no_model_named_is_refused_and_no_one_is_asked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    args = _args("table", tmp_path)
    asked, started = _lists(monkeypatch), _started(monkeypatch)
    before = _files(tmp_path)

    refused = _refused(_run(*args, "--backend", backend, "--api-key", "k"))

    assert refused == (
        f"backend '{backend}' has no default model: pass --model, or save one with `iterate setup`"
    )
    assert asked == []
    assert started == []
    assert _files(tmp_path) == before


@pytest.mark.parametrize(
    ("saved", "whose"),
    [
        ({"backend": "ollama", "model": "gemma4:12b"}, "gemma4:12b, is for ollama"),
        (
            {"backend": "vllm", "model": "my-llama", "base_url": "http://gpu:8000/v1"},
            "my-llama, is for vllm at http://gpu:8000/v1",
        ),
    ],
)
def test_a_model_saved_for_another_backend_is_not_used_and_the_refusal_says_so(
    tmp_path: Path, saved: dict[str, Any], whose: str
) -> None:
    userconfig.save_user_config(saved)

    refused = _refused(
        _run(*_args("table", tmp_path), "--backend", "openai", "--api-key", "sk-harness")
    )

    assert refused.endswith(f"or save one with `iterate setup`. The model saved, {whose}")


@pytest.mark.parametrize(
    ("given", "says"),
    [
        (["--api-key", "k"], "The model saved, my-llama, is for vllm at http://gpu:8000/v1"),
        (
            ["--model", "gpt-6-luna"],
            "The key saved is for vllm at http://gpu:8000/v1, so it is not sent here",
        ),
    ],
)
def test_the_password_in_a_saved_address_is_never_printed(
    tmp_path: Path, given: list[str], says: str
) -> None:
    saved = {"backend": "vllm", "model": "my-llama", "api_key": "vllm-key"}
    userconfig.save_user_config({**saved, "base_url": "http://me:hunter2@gpu:8000/v1"})

    result = _run(*_args("table", tmp_path), "--backend", "openai", *given)

    assert _refused(result).endswith(says)
    assert "hunter2" not in result.output


class _Proposes(BaseHTTPRequestHandler):
    """A server that runs the loop: each call to it is answered with one model to try."""

    def do_POST(self) -> None:
        self.rfile.read(int(self.headers["Content-Length"]))
        tried = json.dumps({"model": "sklearn.linear_model.LogisticRegression"})
        call = {"name": "propose_candidate", "arguments": tried}
        calls = [{"id": "c1", "type": "function", "function": call}]
        message = {"role": "assistant", "content": None, "tool_calls": calls}
        choice = {"index": 0, "finish_reason": "tool_calls", "message": message}
        reply = {"id": "r", "object": "chat.completion", "created": 0, "model": "my-llama"}
        body = json.dumps({**reply, "choices": [choice]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args: object) -> None:
        pass


def test_a_run_that_calls_an_address_with_a_password_never_prints_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The library under the installed openai one logs every address it calls, whole. The
    calls here are real, to a server on this machine."""
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    root = logging.getLogger()
    libraries = [logging.getLogger(n) for n in ("httpx", "httpcore", "httpx2", "httpcore2", "e2b")]
    before = [(each, each.handlers[:], each.level) for each in (root, *libraries)]
    args = [*_args("spec", tmp_path), "--max-iterations", "1", "--no-research"]
    with TCPServer(("127.0.0.1", 0), _Proposes) as server:
        threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
        address = f"http://me:hunter2@127.0.0.1:{server.server_address[1]}/v1"
        saved = {"backend": "vllm", "model": "my-llama", "api_key": "vllm-key"}
        userconfig.save_user_config({**saved, "base_url": address})
        try:
            # A run that finds the suite's handlers sets up no logging of its own.
            root.handlers.clear()
            for library in libraries:
                library.setLevel(logging.NOTSET)
            result = _run(*args)
        finally:
            for each, handlers, level in before:
                each.handlers[:] = handlers
                each.setLevel(level)
            server.shutdown()

    assert result.exit_code == 0, result.output
    assert "orchestrator: iteration 1" in result.output
    assert "hunter2" not in result.output


@pytest.mark.parametrize(
    ("flag", "saved", "env", "named"),
    [
        ("gpt-flag", "gpt-saved", "gpt-env", "gpt-flag"),
        (None, "gpt-saved", "gpt-env", "gpt-saved"),
        (None, None, "gpt-env", "gpt-env"),
    ],
)
def test_the_model_asked_about_is_the_one_the_harness_is_built_with(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    flag: str | None,
    saved: str | None,
    env: str,
    named: str,
) -> None:
    monkeypatch.setenv("ITERATE_MODEL", env)
    kept = {"backend": "openai", "api_key": "sk-saved"} | ({"model": saved} if saved else {})
    userconfig.save_user_config(kept)
    asked = _lists(monkeypatch, named)
    ran = _stub_run_supervised(monkeypatch)

    result = _run(*_args("table", tmp_path), *(["--model", flag] if flag else []))

    assert result.exit_code == 0, result.output
    assert asked == [("openai", "sk-saved", named)]
    harness = dict(ran["harness"])
    assert _BUILD_CLIENT(harness.pop("backend"), **harness).model == named


def test_iterate_model_in_the_projects_env_file_names_the_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / ".env").write_text("ITERATE_MODEL=openai/gpt-oss-120b\nGROQ_API_KEY=gsk-own\n")
    asked = _lists(monkeypatch, "openai/gpt-oss-120b")
    _stub_run_supervised(monkeypatch)

    result = _run(*_args("table", tmp_path), "--backend", "groq")

    assert result.exit_code == 0, result.output
    assert asked == [("groq", "gsk-own", "openai/gpt-oss-120b")]


def test_a_blank_iterate_model_names_none(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ITERATE_MODEL", "  ")
    refused = _refused(_run(*_args("table", tmp_path), "--backend", "groq", "--api-key", "k"))
    assert refused.endswith("pass --model, or save one with `iterate setup`")


@pytest.mark.parametrize(
    "company",
    [
        ["--backend", "openai"],
        ["--backend", "openai-compatible", "--base-url", "https://api.anthropic.com/v1/"],
    ],
)
def test_the_ollama_model_a_copied_env_file_names_is_none_of_a_companys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, repo_root: Path, company: list[str]
) -> None:
    (tmp_path / ".env").write_bytes((repo_root / ".env.example").read_bytes())
    asked = _lists(monkeypatch)

    refused = _refused(_run(*_args("table", tmp_path), *company, "--api-key", "k"))

    assert refused == (
        f"backend '{company[1]}' has no default model: pass --model, or save one with "
        "`iterate setup`. ITERATE_MODEL names qwen3:14b, an Ollama model"
    )
    assert asked == []


def test_a_server_you_run_takes_that_model_by_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ITERATE_MODEL", "qwen3:14b")
    asked = _lists(monkeypatch)
    _stub_run_supervised(monkeypatch)
    server = ["--backend", "vllm", "--base-url", "http://gpu:8000/v1", "--api-key", "k"]

    result = _run(*_args("table", tmp_path), *server)

    assert result.exit_code == 0, result.output
    assert asked == []


def test_ollama_keeps_its_default_and_is_not_asked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked = _lists(monkeypatch)
    ran = _stub_run_supervised(monkeypatch)

    result = _run(*_args("table", tmp_path))

    assert result.exit_code == 0, result.output
    assert ran["harness"] == {
        "backend": "ollama",
        "model": None,
        "base_url": None,
        "api_key": None,
    }
    assert asked == []


# ─── iterate config ──────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("saved", "env", "shown"),
    [
        (
            {"backend": "ollama"},
            None,
            "qwen3:14b (the default; gemma4:12b where Ollama has that one and not this)",
        ),
        ({"backend": "ollama"}, "gemma4:12b", "gemma4:12b"),
        ({"backend": "openai", "model": "gpt-6-luna"}, "gemma4:12b", "gpt-6-luna"),
        ({"backend": "openai"}, "gpt-6-luna", "gpt-6-luna"),
        (
            {"backend": "openai"},
            None,
            "none (backend 'openai' has no default model: pass --model, or save one with "
            "`iterate setup`)",
        ),
        (
            {"backend": "openai"},
            "qwen3:14b",
            "none (backend 'openai' has no default model: pass --model, or save one with "
            "`iterate setup`. ITERATE_MODEL names qwen3:14b, an Ollama model)",
        ),
    ],
)
def test_config_shows_the_model_a_run_will_use(
    monkeypatch: pytest.MonkeyPatch, saved: dict[str, Any], env: str | None, shown: str
) -> None:
    if env is not None:
        monkeypatch.setenv("ITERATE_MODEL", env)
    userconfig.save_user_config(saved)

    result = runner.invoke(app, ["config"])

    assert result.exit_code == 0, result.output
    assert f"  model:       {shown}" in result.output.splitlines()


# ─── iterate setup ───────────────────────────────────────────────────────


def _at_a_terminal(monkeypatch: pytest.MonkeyPatch, *answers: str) -> list[tuple[str, str, bool]]:
    """The wizard with someone at its terminal, up to the question after the model.
    Returns each question asked: its words, its default, and whether that is shown."""
    asked: list[tuple[str, str, bool]] = []
    left = list(answers)

    def prompt(text: str, default: str = "", show_default: bool = True, **kwargs: Any) -> str:
        if not left:
            raise typer.Abort()
        asked.append((text, default, show_default))
        return left.pop(0) or default

    monkeypatch.setattr(sys, "stdin", _Terminal())
    monkeypatch.setattr(typer, "prompt", prompt)
    with pytest.raises(typer.Abort):
        cli_module.setup()
    assert left == []
    return asked[1:]


@pytest.mark.parametrize("backend", _OTHERS)
def test_setup_at_a_terminal_asks_again_until_a_model_is_named(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], backend: str
) -> None:
    question = ("Model name", "", False)
    assert _at_a_terminal(monkeypatch, backend, "", "  ", "my-model") == [question] * 3
    assert capsys.readouterr().out.count(f"{backend} has no default model. Name one it serves") == 2


def test_setup_offers_the_model_saved_for_the_same_backend_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    userconfig.save_user_config({"backend": "openai", "model": "gpt-6-luna"})
    assert _at_a_terminal(monkeypatch, "openai", "") == [("Model name", "gpt-6-luna", True)]
    assert _at_a_terminal(monkeypatch, "groq", "llama") == [("Model name", "", False)]


@pytest.mark.parametrize(
    ("saved", "default", "shown"), [({}, "", False), ({"model": "gemma4:12b"}, "gemma4:12b", True)]
)
def test_setup_asks_for_ollamas_model_as_before(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    saved: dict[str, Any],
    default: str,
    shown: bool,
) -> None:
    userconfig.save_user_config({"backend": "ollama", **saved})
    question = ("Model name (blank = backend default)", default, shown)
    assert _at_a_terminal(monkeypatch, "ollama", "") == [question]
    assert "no default model" not in capsys.readouterr().out


def test_a_blank_piped_to_setup_is_taken_and_the_next_line_is_still_the_key() -> None:
    result = runner.invoke(app, ["setup"], input="openai\n\nsk-piped\nlocal\nn\nany\n\n\n")

    assert result.exit_code == 0, result.output
    assert userconfig.load_user_config() == {
        "backend": "openai",
        "api_key": "sk-piped",
        "compute": "local",
        "install": False,
    }
    assert result.output.count("Model name: ") == 1
    lines = result.output.splitlines()
    said = (
        "model: none saved, and openai has no default, so each run needs --model or ITERATE_MODEL"
    )
    assert lines.count(said) == 1
    assert lines.index(said) < lines.index("keys")


@pytest.mark.parametrize(
    ("saved", "answers", "model"),
    [
        ({}, "openai\n gpt-6-luna \nsk-piped\nlocal\nn\nany\n\n\n", "gpt-6-luna"),
        ({"model": "gpt-6-luna"}, "openai\n\nsk-piped\nlocal\nn\nany\n\n\n", "gpt-6-luna"),
        ({}, "ollama\n\nlocal\nn\nany\n\n\n", None),
    ],
)
def test_setup_says_no_model_is_saved_only_when_a_run_would_miss_it(
    saved: dict[str, Any], answers: str, model: str | None
) -> None:
    userconfig.save_user_config({"backend": "openai", **saved})

    result = runner.invoke(app, ["setup"], input=answers)

    assert result.exit_code == 0, result.output
    assert userconfig.load_user_config().get("model") == model
    assert "none saved, and" not in result.output
