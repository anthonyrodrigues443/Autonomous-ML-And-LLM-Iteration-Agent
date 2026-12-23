"""`iterate setup` asks for the GCP key, checks it with one free call and says what it
saved; the first-run wizard also starts on a first `iterate prices refresh`, only when
someone at a terminal can answer; and a config from before the key points to setup.
Google is a stub client: no test reaches it."""

from __future__ import annotations

import errno
import io
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest
import typer
from typer.testing import CliRunner

import iterate
from iterate import cli as cli_module
from iterate import userconfig
from iterate.cli import app
from iterate.core import prices
from iterate.userconfig import SavedProvider

pytestmark = pytest.mark.unit

MARKER = "SETUPLEAK-k3Pq9w"
KEY = f"AIzaSy-{MARKER}-good-77"
OTHER = f"AIzaSy-{MARKER}-other-11"
SAVED = f"AIzaSy-{MARKER}-saved-22"
# ollama, no model, local, no installs, any provider: the questions before the GCP key
BEFORE_GCP = "ollama\n\nlocal\nn\nany\n"
REFUSED = {
    400: {
        "error": {"code": 400, "message": f"API key not valid. {KEY}", "status": "INVALID_ARGUMENT"}
    },
    403: {"error": {"code": 403, "message": f"Cloud Billing API is disabled. {KEY}"}},
}
SHIPPED = "gcp: skipped, so GCP machine prices are the shipped rows of 2026-12-22"
runner = CliRunner()


@pytest.fixture(autouse=True)
def _own_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))


def _google(monkeypatch: pytest.MonkeyPatch, *replies: int | str) -> list[httpx.Request]:
    """Google's catalog answering each call in turn: 200, another status (400 and 403
    with Google's refusals), or "down" for no answer. Returns the requests it was sent."""
    seen: list[httpx.Request] = []
    queue = list(replies)

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        reply = queue.pop(0)
        if reply == "down":
            raise httpx.ConnectError("nodename nor servname provided", request=request)
        if reply == 200:
            return httpx.Response(200, json={"skus": [{"description": "one"}]})
        assert isinstance(reply, int)
        if reply in REFUSED:
            return httpx.Response(reply, json=REFUSED[reply])
        return httpx.Response(reply, text="unavailable")

    monkeypatch.setattr(
        prices, "_gcp_client", lambda timeout: httpx.Client(transport=httpx.MockTransport(handle))
    )
    return seen


def _said(output: str) -> str:
    return " ".join(output.split())


def _summary(output: str) -> list[str]:
    lines = output.splitlines()
    return [line.strip() for line in lines[lines.index("keys") + 1 :] if line.strip()]


def _saved_gcp() -> Any:
    return userconfig.load_user_config().get(userconfig.GCP_PRICING_KEY)


def _no_key_shown(output: str) -> None:
    assert MARKER not in output
    assert MARKER not in output.replace("\n", "")


# ─── the question ────────────────────────────────────────────────────────


def test_a_key_google_takes_is_saved_after_one_free_call_for_one_sku(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = _google(monkeypatch, 200)

    result = runner.invoke(app, ["setup"], input=f"{BEFORE_GCP}{KEY}\n")

    assert result.exit_code == 0, result.output
    assert _saved_gcp() == KEY
    assert len(seen) == 1
    assert dict(seen[0].url.params) == {"pageSize": "1"}
    assert seen[0].headers[prices.GCP_KEY_HEADER] == KEY
    assert (
        "GCP API key, for live GCP machine prices (blank = the shipped GCP prices)" in result.output
    )
    assert "enable the Cloud Billing API and create an API key restricted to it" in _said(
        result.output
    )
    assert _summary(result.output) == ["gcp: saved, and Google's catalog took it"]
    assert userconfig.config_path().stat().st_mode & 0o077 == 0
    _no_key_shown(result.output)


def test_a_blank_answer_keeps_the_saved_key_and_calls_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    userconfig.save_user_config({"backend": "ollama", userconfig.GCP_PRICING_KEY: SAVED})
    seen = _google(monkeypatch)

    result = runner.invoke(app, ["setup"], input=f"{BEFORE_GCP}\n")

    assert result.exit_code == 0, result.output
    assert _saved_gcp() == SAVED
    assert seen == []
    assert "GCP API key, for live GCP machine prices (blank = keep the saved one)" in result.output
    assert _summary(result.output) == ["gcp: kept the saved one"]
    _no_key_shown(result.output)


def test_a_blank_answer_with_nothing_saved_leaves_the_shipped_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = _google(monkeypatch)

    result = runner.invoke(app, ["setup"], input=f"{BEFORE_GCP}\n")

    assert result.exit_code == 0, result.output
    assert userconfig.GCP_PRICING_KEY not in userconfig.load_user_config()
    assert seen == []
    assert _summary(result.output) == [SHIPPED]


@pytest.mark.parametrize(
    ("status", "why"),
    [
        (400, "Google refused the key (HTTP 400): it is not a valid API key"),
        (
            403,
            "Google refused the key (HTTP 403): the Cloud Billing API must be enabled on the "
            "key's project, and the key restricted to that API",
        ),
    ],
)
def test_a_refused_key_says_why_and_is_asked_for_once_more(
    monkeypatch: pytest.MonkeyPatch, status: int, why: str
) -> None:
    seen = _google(monkeypatch, status, 200)

    result = runner.invoke(app, ["setup"], input=f"{BEFORE_GCP}{OTHER}\n{KEY}\n")

    assert result.exit_code == 0, result.output
    assert _saved_gcp() == KEY
    assert [r.headers[prices.GCP_KEY_HEADER] for r in seen] == [OTHER, KEY]
    assert f"{why}; paste it again, or leave it blank to skip" in _said(result.output)
    assert result.output.count("GCP API key, for live GCP machine prices") == 2
    assert _summary(result.output) == ["gcp: saved, and Google's catalog took it"]
    _no_key_shown(result.output)


def test_a_key_refused_twice_is_not_saved_and_the_saved_one_stands(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    userconfig.save_user_config({"backend": "ollama", userconfig.GCP_PRICING_KEY: SAVED})
    seen = _google(monkeypatch, 400, 403)

    result = runner.invoke(app, ["setup"], input=f"{BEFORE_GCP}{OTHER}\n{KEY}\nthird\n")

    assert result.exit_code == 0, result.output
    assert _saved_gcp() == SAVED
    assert len(seen) == 2
    assert result.output.count("GCP API key, for live GCP machine prices") == 2
    assert "restricted to that API; not saved" in _said(result.output)
    assert _summary(result.output) == [
        "gcp: not saved, since Google refused it; the saved one stands"
    ]
    _no_key_shown(result.output)


def test_a_refusal_then_a_blank_skips_with_nothing_saved(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _google(monkeypatch, 400)

    result = runner.invoke(app, ["setup"], input=f"{BEFORE_GCP}{OTHER}\n\n")

    assert result.exit_code == 0, result.output
    assert userconfig.GCP_PRICING_KEY not in userconfig.load_user_config()
    assert len(seen) == 1
    assert _summary(result.output) == [
        "gcp: not saved, since Google refused it, so GCP machine prices are the shipped rows "
        "of 2026-12-22"
    ]


@pytest.mark.parametrize(
    ("reply", "why"),
    [
        ("down", "no answer from Google's catalog (ConnectError)"),
        (503, "Google's catalog answered HTTP 503"),
    ],
)
def test_with_no_answer_from_google_the_key_is_saved_with_a_note(
    monkeypatch: pytest.MonkeyPatch, reply: int | str, why: str
) -> None:
    seen = _google(monkeypatch, reply)

    result = runner.invoke(app, ["setup"], input=f"{BEFORE_GCP}{KEY}\n")

    assert result.exit_code == 0, result.output
    assert _saved_gcp() == KEY
    assert len(seen) == 1
    assert f"gcp: the key could not be checked ({why}); saved anyway" in _said(result.output)
    assert _summary(result.output) == [f"gcp: saved, not checked: {why}"]
    _no_key_shown(result.output)


def test_a_key_in_the_environment_is_named_on_blank_and_said_to_be_read_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(prices.GCP_KEY_ENV, OTHER)
    _google(monkeypatch, 200)

    blank = runner.invoke(app, ["setup"], input=f"{BEFORE_GCP}\n")
    typed = runner.invoke(app, ["setup"], input=f"{BEFORE_GCP}{KEY}\n")

    assert "(blank = read GCP_PRICING_API_KEY)" in blank.output
    assert _summary(blank.output) == [
        "gcp: none saved, so `iterate prices refresh` reads GCP_PRICING_API_KEY"
    ]
    assert _summary(typed.output) == [
        "gcp: saved, and Google's catalog took it; GCP_PRICING_API_KEY is set, and is read "
        "before it"
    ]
    _no_key_shown(blank.output + typed.output)


def test_setup_over_a_file_it_cannot_read_keeps_no_gcp_key_as_it_says(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Valid TOML whose [prompt] list cannot be read: setup starts from nothing, so the
    GCP key it says is gone is gone from the file it writes, and stays in the copy."""
    path = userconfig.config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f'backend = "ollama"\n{userconfig.GCP_PRICING_KEY} = "{SAVED}"\n\n[prompt]\nallowed = 5\n',
        encoding="utf-8",
    )
    seen = _google(monkeypatch)

    result = runner.invoke(app, ["setup"], input=f"{BEFORE_GCP}\n")

    assert result.exit_code == 0, result.output
    assert "Starting from nothing" in _said(result.output)
    assert "(blank = the shipped GCP prices)" in result.output
    assert _summary(result.output) == [SHIPPED]
    assert userconfig.GCP_PRICING_KEY not in userconfig.load_user_config()
    assert prices.gcp_key() == (None, "")
    assert SAVED in path.with_name("config.toml.broken").read_text(encoding="utf-8")
    assert seen == []
    _no_key_shown(result.output)


def _a_cache_in(region: str) -> None:
    hosts = [h for h in prices.shipped().hosts if h.cloud == "gcp"]
    prices.write_cache("gcp", region, hosts, prices.GCP_SKUS_URL)


def test_with_a_gcp_cache_and_no_key_setup_and_config_say_the_cache_stands(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _a_cache_in("us-central1")
    _google(monkeypatch)
    cached = f"the cache of {prices.today()} in us-central1, else the shipped rows of 2026-12-22"

    result = runner.invoke(app, ["setup"], input=f"{BEFORE_GCP}\n")
    shown = runner.invoke(app, ["config"])

    assert result.exit_code == 0, result.output
    assert "(blank = keep the cached GCP prices)" in result.output
    assert _summary(result.output) == [f"gcp: skipped, so GCP machine prices are {cached}"]
    assert f"gcp key: none, so GCP prices are {cached}; to read GCP live" in _said(shown.output)
    assert "shipped GCP prices" not in result.output
    assert prices.load(("gcp",)).sources["gcp"].kind == "refreshed"


def test_config_names_every_region_a_gcp_cache_holds() -> None:
    _a_cache_in("us-central1")
    _a_cache_in("europe-west4")

    shown = runner.invoke(app, ["config"]).output

    assert (
        f"gcp key: none, so GCP prices are the caches of {prices.today()} in "
        f"europe-west4 and {prices.today()} in us-central1, else the shipped rows of "
        "2026-12-22"
    ) in _said(shown)


@pytest.mark.parametrize(
    "answers",
    [
        pytest.param(BEFORE_GCP, id="ending-at-the-gcp-question"),
        pytest.param(f"{BEFORE_GCP}\n", id="a-blank-gcp-key"),
    ],
)
def test_piped_answers_are_read_from_the_pipe_and_never_from_a_terminal(
    tmp_path: Path, answers: str
) -> None:
    """click reads a hidden answer with getpass, which reads the terminal, not the pipe:
    from a terminal a piped setup would wait at the GCP question, and with none it would
    warn on stderr. A real process, since CliRunner swaps getpass out, with no terminal
    of its own (start_new_session)."""
    env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": str(tmp_path),
        "XDG_CONFIG_HOME": str(tmp_path / "config"),
        "XDG_CACHE_HOME": str(tmp_path / "cache"),
        "PYTHONPATH": str(Path(iterate.__file__).resolve().parents[1]),
    }

    done = subprocess.run(
        [sys.executable, "-c", "from iterate.cli import app; app()", "setup"],
        input=answers,
        capture_output=True,
        text=True,
        cwd=tmp_path,
        env=env,
        start_new_session=True,
        timeout=120,
        check=False,
    )

    assert done.returncode == 0, done.stderr
    assert done.stderr == ""
    assert _summary(done.stdout) == [SHIPPED]
    assert (tmp_path / "config" / "iterate" / "config.toml").exists()


def test_ctrl_c_at_the_gcp_question_on_a_terminal_cancels_setup_and_saves_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    userconfig.save_user_config({"backend": "groq", "api_key": "gsk-old"})
    before = userconfig.config_path().read_bytes()
    monkeypatch.setattr(sys, "stdin", _Terminal())
    answers = ["ollama", "", "local", "any"]

    def prompt(text: str, default: Any = None, **kwargs: Any) -> str:
        if text.startswith("GCP API key"):
            raise typer.Abort()
        return answers.pop(0)

    monkeypatch.setattr(typer, "prompt", prompt)
    monkeypatch.setattr(typer, "confirm", lambda text, default=False: False)
    seen = _google(monkeypatch)

    with pytest.raises(typer.Abort):
        cli_module.setup()

    assert answers == []
    assert userconfig.config_path().read_bytes() == before
    assert seen == []


# ─── answers piped in ────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("answers", "asked"),
    [
        pytest.param(BEFORE_GCP, True, id="ending-at-the-gcp-question"),
        pytest.param("openai\ngpt-4o\nsk-x\ne2b\ne2b-x\n", False, id="ending-before-the-providers"),
    ],
)
def test_piped_answers_that_end_before_the_gcp_key_keep_the_saved_one(
    monkeypatch: pytest.MonkeyPatch, answers: str, asked: bool
) -> None:
    userconfig.save_user_config(
        {"backend": "ollama", userconfig.GCP_PRICING_KEY: SAVED},
        allowed=["openai"],
        providers={"openai": SavedProvider("openai", api_key="sk-prompt")},
    )
    seen = _google(monkeypatch)

    result = runner.invoke(app, ["setup"], input=answers)

    assert result.exit_code == 0, result.output
    assert _saved_gcp() == SAVED
    assert seen == []
    assert _summary(result.output)[-1] == "gcp: kept the saved one"
    assert userconfig.load_saved_providers()["openai"].api_key == "sk-prompt"
    assert ("GCP API key" in result.output) is asked


def test_piped_answers_that_end_after_a_refusal_save_the_providers_and_no_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _google(monkeypatch, 400)

    result = runner.invoke(app, ["setup"], input=f"ollama\n\nlocal\nn\ngroq\ngsk-p\n{OTHER}\n")

    assert result.exit_code == 0, result.output
    assert userconfig.load_prompt_settings().allowed == ("groq",)
    assert userconfig.load_saved_providers()["groq"].api_key == "gsk-p"
    assert userconfig.GCP_PRICING_KEY not in userconfig.load_user_config()


# ─── the closing summary ─────────────────────────────────────────────────


def test_the_summary_says_each_key_saved_kept_or_skipped_and_what_a_skip_leaves(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    userconfig.save_user_config(
        {"backend": "groq", "api_key": f"gsk-{MARKER}"},
        allowed=["together"],
        providers={"together": SavedProvider("together", api_key=f"tg-{MARKER}")},
    )
    _google(monkeypatch)
    # groq kept (blank), no model, compute e2b with no key, then openai typed, groq
    # blank, together kept, vllm at an address with no key, and no GCP key
    answers = (
        f"groq\n\n\ne2b\n\nopenai, groq, together, vllm\nsk-{MARKER}\n\n\nhttp://gpu:8000/v1\n\n\n"
    )

    result = runner.invoke(app, ["setup"], input=answers)

    assert result.exit_code == 0, result.output
    assert _summary(result.output) == [
        "harness (groq): kept the saved one",
        "e2b: skipped, so a run on e2b reads E2B_API_KEY",
        "openai (prompt runs): saved",
        "groq (prompt runs): skipped, so a prompt run reads GROQ_API_KEY",
        "together (prompt runs): kept the saved one",
        "vllm (prompt runs): skipped, so it is called with no key",
        SHIPPED,
    ]
    _no_key_shown(result.output)


@pytest.mark.parametrize(
    ("answers", "line"),
    [
        (
            "groq\nllama-3.3-70b\n\nlocal\nn\nany\n\n",
            "harness (groq): skipped, so a run reads GROQ_API_KEY or ITERATE_BACKEND_API_KEY "
            "or --api-key",
        ),
        (
            "openai-compatible\nmy-model\n\nhttp://gpu:8000/v1\nlocal\nn\nany\n\n",
            "harness (openai-compatible): skipped, so a run reads ITERATE_BACKEND_API_KEY or "
            "--api-key",
        ),
    ],
)
def test_the_summary_names_the_variables_a_harness_with_no_key_reads(
    monkeypatch: pytest.MonkeyPatch, answers: str, line: str
) -> None:
    _google(monkeypatch)

    result = runner.invoke(app, ["setup"], input=answers)

    assert result.exit_code == 0, result.output
    assert _summary(result.output) == [line, SHIPPED]


# ─── the first-run wizard ────────────────────────────────────────────────


class _Terminal(io.StringIO):
    def isatty(self) -> bool:
        return True

    def fileno(self) -> int:
        return 0


class _Pipe(io.StringIO):
    def fileno(self) -> int:
        return 0


def _seated(
    monkeypatch: pytest.MonkeyPatch, *, stdin: io.StringIO, stdout: io.StringIO, foreground: bool
) -> list[str]:
    """This process's stdin and stdout, and whether it holds the terminal's foreground.
    Returns where setup was called from."""
    called: list[str] = []
    monkeypatch.setattr(sys, "stdin", stdin)
    monkeypatch.setattr(sys, "stdout", stdout)
    owner = os.getpgrp() if foreground else os.getpgrp() + 1
    monkeypatch.setattr(os, "tcgetpgrp", lambda fd: owner)
    monkeypatch.setattr(cli_module, "setup", lambda: called.append("setup"))
    return called


def test_the_wizard_starts_for_someone_at_the_terminal_with_nothing_saved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out = _Terminal()
    called = _seated(monkeypatch, stdin=_Terminal(), stdout=out, foreground=True)

    cli_module._offer_setup_on_a_first_run()

    assert called == ["setup"]
    assert "No saved config found" in out.getvalue()


@pytest.mark.parametrize(
    ("stdin", "stdout", "foreground"),
    [
        pytest.param(_Terminal, _Terminal, False, id="a-job-in-the-background"),
        pytest.param(_Pipe, _Terminal, True, id="answers-from-a-pipe"),
        pytest.param(_Terminal, _Pipe, True, id="output-to-a-file-or-pipe"),
    ],
)
def test_the_wizard_stays_silent_with_no_one_to_answer(
    monkeypatch: pytest.MonkeyPatch, stdin: type, stdout: type, foreground: bool
) -> None:
    out = stdout()
    called = _seated(monkeypatch, stdin=stdin(), stdout=out, foreground=foreground)

    cli_module._offer_setup_on_a_first_run()

    assert called == []
    assert out.getvalue() == ""


def test_the_wizard_never_starts_once_a_config_is_saved(monkeypatch: pytest.MonkeyPatch) -> None:
    userconfig.save_user_config({"backend": "ollama"})
    out = _Terminal()
    called = _seated(monkeypatch, stdin=_Terminal(), stdout=out, foreground=True)

    cli_module._offer_setup_on_a_first_run()

    assert called == []
    assert out.getvalue() == ""


def test_a_first_prices_refresh_on_a_terminal_asks_setup_first_and_reads_its_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out = _Terminal()
    monkeypatch.setattr(sys, "stdin", _Terminal())
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(os, "tcgetpgrp", lambda fd: os.getpgrp())
    answers = ["ollama", "", "local", "any", KEY, ""]
    asked: list[str] = []

    def prompt(text: str, default: Any = None, **kwargs: Any) -> str:
        asked.append(text)
        return answers.pop(0)

    monkeypatch.setattr(typer, "prompt", prompt)
    monkeypatch.setattr(typer, "confirm", lambda text, default=False: False)
    seen = _google(monkeypatch, 200)
    refreshed: list[Any] = []
    monkeypatch.setattr(
        prices,
        "refresh",
        lambda cloud, region, *, log, **kw: refreshed.append((cloud, region, prices.gcp_key())),
    )

    cli_module.prices_refresh(cloud="gcp", region=None)

    assert answers == []
    assert asked[-2].startswith("GCP API key, for live GCP machine prices")
    assert asked[-1].startswith("Cloud you serve models on")
    assert len(seen) == 1
    assert refreshed == [("gcp", None, (KEY, "the saved config"))]
    assert "No saved config found" in out.getvalue()
    _no_key_shown(out.getvalue())


@pytest.mark.parametrize(
    ("cloud", "region", "says"),
    [
        (None, "europe-west4", "--region needs --cloud"),
        ("oracle", None, "--cloud must be aws | gcp | azure"),
    ],
)
def test_a_first_prices_refresh_checks_its_flags_before_the_wizard(
    monkeypatch: pytest.MonkeyPatch, cloud: str | None, region: str | None, says: str
) -> None:
    out = _Terminal()
    called = _seated(monkeypatch, stdin=_Terminal(), stdout=out, foreground=True)
    monkeypatch.setattr(prices, "refresh", lambda *a, **kw: pytest.fail("refreshed"))

    with pytest.raises(typer.BadParameter, match=says):
        cli_module.prices_refresh(cloud=cloud, region=region)

    assert called == []
    assert out.getvalue() == ""


def test_a_terminal_whose_foreground_cannot_be_read_is_not_owned(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out = _Terminal()
    called = _seated(monkeypatch, stdin=_Terminal(), stdout=out, foreground=True)

    def unreadable(fd: int) -> int:
        raise OSError(errno.ENOTTY, "Inappropriate ioctl for device")

    monkeypatch.setattr(os, "tcgetpgrp", unreadable)

    assert cli_module._stdin_owns_tty() is False
    cli_module._offer_setup_on_a_first_run()
    assert called == []
    assert out.getvalue() == ""


def test_a_first_prices_refresh_with_no_terminal_adds_no_line_and_saves_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(prices, "refresh_timm", lambda **kw: None)
    monkeypatch.setattr(cli_module, "setup", lambda: pytest.fail("setup with no terminal"))

    piped = runner.invoke(app, ["prices", "refresh", "--cloud", "gcp"])
    monkeypatch.setattr(cli_module, "_stdin_owns_tty", lambda: True)
    to_a_pipe = runner.invoke(app, ["prices", "refresh", "--cloud", "gcp"])

    expected = (
        f"timm: fetching timm's published table ({prices.TIMM_CSV_URL})\n"
        "gcp: shipped rows stand (5 machines, 2026-12-22), since no key is set; to read GCP "
        "live, save a free Google key with `iterate setup` or set GCP_PRICING_API_KEY\n"
    )
    assert piped.exit_code == 0, piped.output
    assert piped.output == expected
    assert to_a_pipe.output == expected
    assert not userconfig.exists()


def test_a_first_run_offers_the_wizard_through_the_same_check(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def offered() -> None:
        raise typer.Exit(7)

    monkeypatch.setattr(cli_module, "_offer_setup_on_a_first_run", offered)
    data = tmp_path / "d.csv"
    data.write_text("x,y\n1,0\n", encoding="utf-8")

    result = runner.invoke(app, ["run", "--data", str(data), "--target", "y"])

    assert result.exit_code == 7, result.output


# ─── a config from before the key ───────────────────────────────────────


def _old_config() -> None:
    userconfig.save_user_config(
        {"backend": "groq", "api_key": "gsk-harness"},
        allowed=["openai"],
        providers={"openai": SavedProvider("openai", api_key="sk-prompt")},
    )


def _setup_lines(output: str) -> list[str]:
    return [line for line in output.splitlines() if "`iterate setup`" in line]


def test_an_old_config_with_no_gcp_key_gets_one_line_naming_setup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _old_config()
    monkeypatch.setattr(prices, "refresh_timm", lambda **kw: None)
    monkeypatch.setattr(prices, "refresh_azure", lambda region, **kw: None)
    monkeypatch.setattr(prices, "refresh_aws", lambda region, **kw: None)

    shown = runner.invoke(app, ["prices", "show"])
    refreshed = runner.invoke(app, ["prices", "refresh"])

    assert shown.exit_code == 0, shown.output
    assert refreshed.exit_code == 0, refreshed.output
    assert len(_setup_lines(shown.output)) == 1
    assert len(_setup_lines(refreshed.output)) == 1
    assert "No saved config found" not in refreshed.output


def test_with_a_saved_gcp_key_no_line_names_setup(monkeypatch: pytest.MonkeyPatch) -> None:
    userconfig.save_user_config({"backend": "ollama", userconfig.GCP_PRICING_KEY: SAVED})
    monkeypatch.setattr(prices, "refresh_timm", lambda **kw: None)
    monkeypatch.setattr(prices, "refresh_gcp", lambda region, *, key, **kw: None)

    shown = runner.invoke(app, ["prices", "show"])
    refreshed = runner.invoke(app, ["prices", "refresh", "--cloud", "gcp"])
    hosts = [h for h in prices.shipped().hosts if h.cloud == "gcp"]
    prices.write_cache("gcp", "us-central1", hosts, prices.GCP_SKUS_URL)
    shown_cached = runner.invoke(app, ["prices", "show"])

    assert _setup_lines(shown.output) == []
    assert _setup_lines(refreshed.output) == []
    assert "gcp us-central1: 5 machines, refreshed" in shown_cached.output
    assert _setup_lines(shown_cached.output) == []


def test_a_gcp_cache_with_no_key_is_said_to_stand_and_names_setup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hosts = [h for h in prices.shipped().hosts if h.cloud == "gcp"]
    prices.write_cache("gcp", "us-central1", hosts, prices.GCP_SKUS_URL)
    monkeypatch.setattr(prices, "refresh_timm", lambda **kw: None)
    cached = prices.read_cache("gcp", "us-central1")
    assert cached is not None

    shown = runner.invoke(app, ["prices", "show"])
    refreshed = runner.invoke(app, ["prices", "refresh", "--cloud", "gcp"])

    assert (
        "gcp: no key is set, so a refresh leaves these as they are; to read GCP live, save a "
        "free Google key with `iterate setup` or set GCP_PRICING_API_KEY"
    ) in shown.output
    assert len(_setup_lines(shown.output)) == 1
    assert (
        f"gcp us-central1: the cache of {cached.date} stands (5 machines), since no key is "
        "set; to read GCP live, save a free Google key with `iterate setup` or set "
        "GCP_PRICING_API_KEY"
    ) in refreshed.output
    assert "shipped rows stand" not in refreshed.output
