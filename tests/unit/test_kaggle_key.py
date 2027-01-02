"""A competition on Kaggle and the key that it opens with: where a key is looked for, that one is
asked for only where none works, where it is sent and where it never shows, and what the run says
of Kaggle's own score. A stand-in answers as Kaggle does; no key in here is a real one."""

from __future__ import annotations

import io
import json
import logging
import shutil
import tomllib
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import httpx
import pytest
from typer.testing import CliRunner

from iterate import cli as cli_module
from iterate import userconfig
from iterate.adapters.data import kaggle
from iterate.adapters.data.kaggle import KaggleError, Link, fetch, keys_here, look, source_of
from iterate.cli import app
from iterate.config import get_settings
from iterate.core.scoring import known_as
from tests.unit.test_cli_columns import _IRONY, _commands, _Desk, _error, _Ran, _tweets, desk
from tests.unit.test_cli_kaggle import _csv, _passengers
from tests.unit.test_kaggle import CSV, SIGNED, Kaggle, cut, held, server, site, stop, zipped

if TYPE_CHECKING:
    from collections.abc import Callable

__all__ = ["desk", "server", "site"]

pytestmark = pytest.mark.unit

SAILS = Link("competitions", "sails")
PAGE = "https://www.kaggle.com/competitions/sails"
RIGHT, WRONG = "KGAT_right0right0right", "KGAT_wrong0wrong0wrong"
# Of somebody whom no private competition lets in.
OTHER = "KGAT_other0other0other"
# The name of a user and an older key, as their header holds them.
OLDER = "Basic YW5uOmFiYzEyMw=="
RULES = "You must accept this competition's rules before you'll be able to download files."


class Sails(Kaggle):
    """The competition sails beside the dataset ann/churn."""

    def __init__(self) -> None:
        super().__init__()
        self.takes = {f"Bearer {RIGHT}"}
        self.joined, self.private = True, False
        self.refusal = (403, RULES)
        self.judge: str | None = "Categorization Accuracy"
        self.sails({"train.csv": CSV, "test.csv": b"months\n9\n"})

    def sails(self, files: dict[str, bytes]) -> None:
        self.versions[-1] = zipped(files)

    def answer(self, request: httpx.Request) -> httpx.Response:
        key = request.headers.get("authorization", "")
        opened = key in self.takes
        what, _, name = request.url.path.removeprefix("/api/v1/").rpartition("/")
        if not what.startswith("competitions/"):
            if self.private and what.startswith("datasets/") and not opened:
                self.asked.append(request)
                return httpx.Response(403, json={"code": 403, "message": "denied"})
            return super().answer(request)
        self.asked.append(request)
        if isinstance(instead := self.instead.get("/competitions/"), Exception):
            raise instead
        if instead is not None:
            return instead
        public = what == "competitions/get" and not self.private
        if name != "sails":
            return httpx.Response(404, json={"code": 404, "message": "Not found"})
        if not (opened or public):
            if what == "competitions/get" or key == f"Bearer {OTHER}":
                return httpx.Response(403, json={"code": 403, "message": "denied"})
            return httpx.Response(401, json={"code": 401, "message": "Unauthenticated"})
        if what == "competitions/get":
            return httpx.Response(200, json={"title": "Sails", "evaluationMetric": self.judge})
        if what == "competitions/data/list":
            names = zipfile.ZipFile(io.BytesIO(self.versions[-1])).infolist()
            files = [{"name": one.filename, "totalBytes": one.file_size} for one in names]
            return httpx.Response(200, json={"files": files, "nextPageToken": ""})
        if not self.joined:
            code, words = self.refusal
            return httpx.Response(code, json={"code": code, "message": words})
        address = f"{self.storage}/sets/-1/archive.zip?{SIGNED}"
        return httpx.Response(302, headers={"location": address})

    def keys(self) -> list[str]:
        """What came as a key with each question to Kaggle."""
        ours = (one for one in self.asked if "/api/v1/" in one.url.path)
        return [one.headers.get("authorization", "") for one in ours]


@pytest.fixture
def sails(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Sails:
    """Kaggle with that competition, for a user who has no key yet."""
    made = Sails()

    def client(timeout: httpx.Timeout) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(made.answer), timeout=timeout)

    monkeypatch.setattr(kaggle, "_client", client)
    monkeypatch.setattr(shutil, "disk_usage", lambda folder: SimpleNamespace(free=made.free))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    for name in ("XDG_CACHE_HOME", "XDG_CONFIG_HOME", "KAGGLE_CONFIG_DIR", *_NAMES):
        monkeypatch.delenv(name, raising=False)
    get_settings.cache_clear()
    return made


_NAMES = ("KAGGLE_API_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY")


def has(monkeypatch: pytest.MonkeyPatch, **names: str) -> None:
    for name, value in names.items():
        monkeypatch.setenv(name, value)
    get_settings.cache_clear()


def puts(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def brought(**how: Any) -> tuple[Path, list[str]]:
    said: list[str] = []
    return fetch(look(SAILS, say=said.append, **how), say=said.append), said


def refused(link: Link = SAILS, **how: Any) -> str:
    with pytest.raises(KaggleError) as why:
        fetch(look(link, **how), say=lambda line: None)
    return str(why.value)


# ─── where a key is looked for ───────────────────────────────────────────────


def _env(patch: pytest.MonkeyPatch, home: Path) -> None:
    has(patch, KAGGLE_API_TOKEN=RIGHT)


def _project(patch: pytest.MonkeyPatch, home: Path) -> None:
    puts(home.parent / ".env", f"KAGGLE_API_TOKEN={RIGHT}\n")
    get_settings.cache_clear()


def _from_a_file(patch: pytest.MonkeyPatch, home: Path) -> None:
    has(patch, KAGGLE_API_TOKEN=f"{RIGHT}\r\n")


def _older(patch: pytest.MonkeyPatch, home: Path) -> None:
    has(patch, KAGGLE_USERNAME="ann", KAGGLE_KEY="abc123")


def _older_from_a_file(patch: pytest.MonkeyPatch, home: Path) -> None:
    has(patch, KAGGLE_USERNAME="ann\r", KAGGLE_KEY="abc123\r")


def _saved(patch: pytest.MonkeyPatch, home: Path) -> None:
    userconfig.save_kaggle_key(RIGHT)


def _tools(patch: pytest.MonkeyPatch, home: Path) -> None:
    puts(home / ".kaggle/access_token", f"{RIGHT}\n")


ANNS = json.dumps({"username": "ann", "key": "abc123"})


def _older_tools(patch: pytest.MonkeyPatch, home: Path) -> None:
    puts(home / ".kaggle/kaggle.json", ANNS)


def _on_linux(patch: pytest.MonkeyPatch, home: Path) -> None:
    puts(home / ".config/kaggle/kaggle.json", ANNS)


def _in_another_settings_folder(patch: pytest.MonkeyPatch, home: Path) -> None:
    patch.setenv("XDG_CONFIG_HOME", str(home / "x"))
    puts(home / "x/kaggle/kaggle.json", ANNS)


def _elsewhere(patch: pytest.MonkeyPatch, home: Path) -> None:
    patch.setenv("KAGGLE_CONFIG_DIR", str(home / "k"))
    puts(home / "k/kaggle.json", ANNS)


def _a_new_one_beside_it(patch: pytest.MonkeyPatch, home: Path) -> None:
    """Kaggle's tools read that one here, whatever the other folder is."""
    patch.setenv("KAGGLE_CONFIG_DIR", str(home / "k"))
    _tools(patch, home)


@pytest.mark.parametrize(
    ("put", "where"),
    [
        (_env, "KAGGLE_API_TOKEN"),
        (_from_a_file, "KAGGLE_API_TOKEN"),
        (_project, "KAGGLE_API_TOKEN"),
        (_older, "KAGGLE_KEY"),
        (_older_from_a_file, "KAGGLE_KEY"),
        (_saved, "~/.config/iterate/config.toml"),
        (_tools, "~/.kaggle/access_token"),
        (_older_tools, "~/.kaggle/kaggle.json"),
        (_on_linux, "~/.config/kaggle/kaggle.json"),
        (_in_another_settings_folder, "~/x/kaggle/kaggle.json"),
        (_elsewhere, "~/k/kaggle.json"),
        (_a_new_one_beside_it, "~/.kaggle/access_token"),
    ],
)
def test_a_key_is_found_wherever_one_lies(
    sails: Sails,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    put: Callable[[pytest.MonkeyPatch, Path], None],
    where: str,
) -> None:
    put(monkeypatch, tmp_path / "home")
    sails.takes.add(OLDER)
    found = look(SAILS)
    assert found.key is not None
    assert found.key.where == where
    # Without the key it says whether there is such a competition, and how it is judged.
    assert sails.keys()[0] == ""
    assert {*sails.keys()[1:]} == {found.key.sent}


def test_the_keys_are_tried_in_one_order(
    sails: Sails, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for put in (_on_linux, _older_tools, _tools, _saved, _older, _env):
        put(monkeypatch, tmp_path / "home")
    places = ["KAGGLE_API_TOKEN", "KAGGLE_KEY", "~/.config/iterate/config.toml"]
    places += ["~/.kaggle/access_token", "~/.kaggle/kaggle.json", "~/.config/kaggle/kaggle.json"]
    assert [key.where for key in keys_here()] == places
    # The folder that is named stands in the place of ~/.kaggle, and no file is read twice.
    monkeypatch.setenv("KAGGLE_CONFIG_DIR", str(tmp_path / "home/.config/kaggle"))
    assert [key.where for key in keys_here()] == [*places[:4], places[5]]


def test_a_key_that_does_not_open_it_is_no_end_while_there_is_another(
    sails: Sails, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    has(monkeypatch, KAGGLE_API_TOKEN=WRONG)
    _older_tools(monkeypatch, tmp_path / "home")
    line = refused()
    assert line.startswith(
        "Kaggle does not open sails with the key in KAGGLE_API_TOKEN or ~/.kaggle/kaggle.json. Join"
    )
    _tools(monkeypatch, tmp_path / "home")
    assert held(brought()[0]) == {"train.csv": CSV, "test.csv": b"months\n9\n"}


@pytest.mark.parametrize("odd", ["", "two words", "ké", "a\nb"])
def test_what_can_be_no_key_is_not_sent(
    sails: Sails, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, odd: str
) -> None:
    has(monkeypatch, KAGGLE_API_TOKEN=odd, KAGGLE_KEY="abc123")
    home = tmp_path / "home"
    puts(home / ".kaggle/access_token", odd)
    puts(home / ".kaggle/kaggle.json", "[1]")
    puts(home / ".config/iterate/config.toml", "not toml")
    assert "gives its files only with a key" in refused()
    assert sails.keys() == [""]


def test_with_nobody_to_ask_it_says_how_to_come_by_a_key(sails: Sails) -> None:
    assert refused() == (
        "sails is a competition, and Kaggle gives its files only with a key, to people who joined "
        f"it. Join it on {PAGE}/rules, make a key on https://www.kaggle.com/settings/api and set "
        "it as KAGGLE_API_TOKEN. Then type the same command again"
    )


# ─── the one that is pasted ──────────────────────────────────────────────────


def test_a_pasted_key_is_saved_once_kaggle_takes_it(
    sails: Sails, monkeypatch: pytest.MonkeyPatch
) -> None:
    has(monkeypatch, KAGGLE_API_TOKEN=WRONG)
    told: list[str] = []
    pasted = iter([WRONG, "two words", f" export KAGGLE_API_TOKEN='{RIGHT}'\n"])

    def ask(why: str) -> str:
        told.append(why)
        assert userconfig.KAGGLE_KEY not in userconfig.load_user_config()
        return next(pasted)

    home, said = brought(ask=ask)
    assert held(home)["train.csv"] == CSV
    assert said[0] == "Kaggle took the key. It is saved in ~/.config/iterate/config.toml"
    one = "Kaggle does not open sails with"
    assert told == [f"{one} the key in KAGGLE_API_TOKEN", f"{one} that key", f"{one} that key"]
    assert userconfig.load_user_config()[userconfig.KAGGLE_KEY] == RIGHT
    assert userconfig.config_path().stat().st_mode & 0o077 == 0
    # The next competition finds it, and setup leaves it where it is.
    assert look(SAILS).link == SAILS
    userconfig.save_user_config({"backend": "ollama"}, keep_gcp=False)
    assert userconfig.load_user_config()[userconfig.KAGGLE_KEY] == RIGHT


@pytest.mark.parametrize(
    "pasted",
    [
        f"$ export KAGGLE_API_TOKEN={RIGHT}  # copied from the settings",
        f"KAGGLE_API_TOKEN = \u201c{RIGHT}\u201d",
        f"my key is {RIGHT}.",
        f"\u200b{RIGHT};",
    ],
)
def test_a_key_is_taken_out_of_the_line_it_was_copied_with(sails: Sails, pasted: str) -> None:
    once = iter([pasted])
    brought(ask=lambda why: next(once))
    assert {*sails.keys()} == {"", f"Bearer {RIGHT}"}


@pytest.mark.parametrize("odd", ["two words", "ké", "KGAT_ké", "a\nb"])
def test_a_paste_that_can_be_no_key_is_not_sent(sails: Sails, odd: str) -> None:
    pasted = iter([odd, RIGHT])
    brought(ask=lambda why: next(pasted))
    assert {*sails.keys()} == {"", f"Bearer {RIGHT}"}


def test_the_key_goes_into_the_settings_and_nothing_else_in_them_changes(sails: Sails) -> None:
    mine = (
        '# mine\nbackend = "groq"\n# api_key = "parked"\n\n[harness]\nbackend = "openai"\n\n'
        '[notes]\nkey = 1\n'
    )
    puts(userconfig.config_path(), mine)
    for key in (WRONG, RIGHT):
        userconfig.save_kaggle_key(key)
    text = userconfig.config_path().read_text()
    assert text.endswith(f"\n{mine}")
    assert tomllib.loads(text) == {userconfig.KAGGLE_KEY: RIGHT, **tomllib.loads(mine)}
    assert userconfig.config_path().stat().st_mode & 0o077 == 0


def test_a_line_of_that_name_in_a_table_of_yours_stays(sails: Sails) -> None:
    mine = '[notes]\nkaggle_api_token = "of a friend"\n'
    puts(userconfig.config_path(), f'kaggle_api_token = "old"\n{mine}')
    userconfig.save_kaggle_key(RIGHT)
    assert userconfig.config_path().read_text() == f'kaggle_api_token = "{RIGHT}"\n{mine}'


@pytest.mark.parametrize("there", [None, "not toml", "[notes]\nkaggle_api_token = 1\n"])
def test_a_key_that_cannot_be_saved_is_used_all_the_same(sails: Sails, there: str | None) -> None:
    path = userconfig.config_path()
    if there is None:
        puts(path.parent, "a file in the way")
    else:
        puts(path, there)
    home, said = brought(ask=lambda why: RIGHT)
    assert held(home)["train.csv"] == CSV
    assert said[0] == (
        "Kaggle took the key. It cannot be saved in ~/.config/iterate/config.toml, so the next run "
        "asks for it again"
    )
    assert there is None or path.read_text() == there


def test_a_name_that_no_competition_has_is_told_before_a_key_is_asked_for(sails: Sails) -> None:
    def never(why: str) -> str:
        raise AssertionError(why)

    assert refused(Link("competitions", "sailz"), ask=never) == (
        "Kaggle has no competition called sailz. Open it there and copy its address"
    )


def test_who_has_not_joined_is_told_where_and_the_key_is_kept(sails: Sails) -> None:
    sails.joined = False
    way = f"Open {PAGE}/rules, join it and accept its rules. Then type the same command again"
    assert refused(ask=lambda why: RIGHT) == f"you have not joined sails yet. {way}"
    sails.refusal = (403, "denied")
    assert refused() == f"most likely you have not joined sails yet. {way}"
    sails.joined = True
    assert held(brought()[0])["train.csv"] == CSV


def test_with_keys_of_two_accounts_the_line_says_which_one_has_not_joined(
    sails: Sails, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sails.joined = False
    _tools(monkeypatch, tmp_path / "home")
    _older_tools(monkeypatch, tmp_path / "home")
    assert refused().startswith(
        "you have not joined sails yet with the account of the key in ~/.kaggle/access_token. Open"
    )


@pytest.mark.parametrize("status", [401, 404])
def test_files_that_kaggle_lists_and_does_not_give_out_are_told(
    sails: Sails, monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    has(monkeypatch, KAGGLE_API_TOKEN=RIGHT)
    sails.joined, sails.refusal = False, (status, "no")
    assert refused() == (
        f"Kaggle does not give out the files of sails (HTTP {status}). See on {PAGE} whether they "
        "can be downloaded, and pass the one you need"
    )


def test_a_competition_without_files_is_told(
    sails: Sails, monkeypatch: pytest.MonkeyPatch
) -> None:
    has(monkeypatch, KAGGLE_API_TOKEN=RIGHT)
    sails.sails({})
    assert refused() == "sails holds no files"


# ─── where a key goes ────────────────────────────────────────────────────────


def test_the_key_goes_to_kaggle_alone_and_shows_nowhere(
    sails: Sails, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    has(monkeypatch, KAGGLE_API_TOKEN=RIGHT)
    sails.between = cut
    shown = [refused()]
    assert "The same command goes on from there" in shown[0]
    sails.between = lambda: None
    found = look(SAILS)
    home, said = brought()
    assert len(sails.downloads()) == 2
    for one in sails.asked:
        assert ("authorization" in one.headers) <= (one.url.host == "www.kaggle.com")
    shown += [repr(found), str(found), *said, caplog.text, source_of(home / "train.csv")]
    assert not any(RIGHT in text or SIGNED in text for text in shown)
    kept = (one.read_bytes() for one in tmp_path.rglob("*") if one.is_file())
    assert not any(RIGHT.encode() in content for content in kept)


def test_a_public_dataset_gets_no_key_and_a_private_one_gets_it(
    sails: Sails, monkeypatch: pytest.MonkeyPatch
) -> None:
    has(monkeypatch, KAGGLE_API_TOKEN=RIGHT)
    churn = Link("datasets", "ann/churn")
    fetch(look(churn), say=lambda line: None)
    assert look(churn).here
    assert {*sails.keys()} == {""}
    sails.private = True
    mine = Link("datasets", "ann/churn", version=1)
    shutil.rmtree(look(churn).home)
    assert held(fetch(look(mine), say=lambda line: None)) == {"churn.csv": CSV}
    sails.takes = set()
    shutil.rmtree(look(churn).home)
    assert refused(churn).endswith(
        "If it is yours, see that it is open to the key in KAGGLE_API_TOKEN, or make a new one on "
        "https://www.kaggle.com/settings/api"
    )
    monkeypatch.delenv("KAGGLE_API_TOKEN")
    get_settings.cache_clear()
    assert refused(churn).endswith(
        "If it is yours, make a key on https://www.kaggle.com/settings/api and set it as "
        "KAGGLE_API_TOKEN"
    )


def test_a_newer_version_of_a_private_dataset_is_told(
    sails: Sails, monkeypatch: pytest.MonkeyPatch
) -> None:
    has(monkeypatch, KAGGLE_API_TOKEN=RIGHT)
    churn, sails.private = Link("datasets", "ann/churn"), True
    fetch(look(churn), say=lambda line: None)
    sails.holds({"churn.csv": CSV}, version=2)
    assert look(churn).newer == 2


def test_a_private_competition_opens_with_the_key_of_who_is_in_it(
    sails: Sails, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kaggle says 403 to everybody else, and 404 of a name that nobody has."""
    sails.private = True
    assert "gives its files only with a key" in refused()
    has(monkeypatch, KAGGLE_API_TOKEN=OTHER)
    assert refused().startswith("Kaggle does not open sails with the key in KAGGLE_API_TOKEN. Join")
    asked: list[str] = []
    home, said = brought(ask=lambda why: asked.append(why) or RIGHT)
    assert held(home)["train.csv"] == CSV
    assert len(asked) == 1
    # Many a slip in a name leads to one that is closed.
    assert said[0] == (
        "sails is open to nobody but its members. If you mean another one, open that on Kaggle "
        "and copy its address"
    )
    # That one is no end while the one that was saved opens it.
    assert look(SAILS).score == "Categorization Accuracy"


def test_an_answer_of_another_shape_is_told(sails: Sails) -> None:
    sails.instead["/competitions/"] = httpx.Response(200, json=[])
    assert refused().startswith("Kaggle's answer cannot be read")


def test_what_is_here_needs_no_key_and_no_network(
    sails: Sails, monkeypatch: pytest.MonkeyPatch
) -> None:
    has(monkeypatch, KAGGLE_API_TOKEN=RIGHT)
    home, said = brought()
    assert said == ["sails: 1 KB to download, 5 KB on disk, kept in ~/.cache/iterate/kaggle"]
    assert source_of(home / "train.csv") == f"{PAGE}/data?select=train.csv"
    assert source_of(home) == PAGE
    monkeypatch.delenv("KAGGLE_API_TOKEN")
    get_settings.cache_clear()
    again, said = brought()
    assert (again, look(SAILS).score) == (home, "Categorization Accuracy")
    assert said == [f"sails: here from an earlier run, in {kaggle.short(home)}"]
    sails.instead["/competitions/"] = httpx.ConnectError("")
    assert (brought()[0], look(SAILS).score) == (home, "")


# ─── the command ─────────────────────────────────────────────────────────────


@pytest.fixture
def races(desk: _Desk, sails: Sails, monkeypatch: pytest.MonkeyPatch) -> Sails:
    """The same competition with passengers in it, for the folder of a user."""
    monkeypatch.chdir(desk.folder)
    frame = _passengers()
    form = frame[240:][["PassengerId"]].assign(Survived=0)
    test = frame[240:].drop(columns="Survived")
    sails.sails(
        {"train.csv": _csv(frame[:240]), "test.csv": _csv(test), "form_submission.csv": _csv(form)}
    )
    return sails


@pytest.fixture
def pastes(monkeypatch: pytest.MonkeyPatch) -> Callable[..., list[str]]:
    """What the user pastes, one after the other; the questions come back."""

    def pastes(*keys: str) -> list[str]:
        asked, left = list[str](), iter(keys)

        def secret(question: str) -> str:
            asked.append(question)
            return next(left)

        monkeypatch.setattr(cli_module, "_ask_secret", secret)
        return asked

    return pastes


def test_the_first_competition_asks_for_the_key_and_the_next_run_does_not(
    desk: _Desk, races: Sails, pastes: Callable[..., list[str]]
) -> None:
    asked = pastes(WRONG, RIGHT)
    ran = desk("who survived", PAGE, typed=["yes"])
    assert asked == [
        "Paste the key (it stays hidden, and is saved once Kaggle takes it), or Enter to stop"
    ] * 2
    steps = [
        "sails is a competition. Kaggle gives its files only to people who joined it, with a key.",
        f"  1. Join it and accept its rules: {PAGE}/rules",
        '  2. Make a key, "Generate New Token": https://www.kaggle.com/settings/api',
        "Kaggle does not open sails with that key.",
        f"  1. Join it and accept its rules: {PAGE}/rules",
        '  2. Make a key, "Generate New Token": https://www.kaggle.com/settings/api',
        "Kaggle took the key. It is saved in ~/.config/iterate/config.toml",
        "using train.csv: 240 rows, 5 columns. test.csv has no column Survived and "
        "form_submission.csv has no true answers, so they are left out",
        "its files lie in ~/.cache/iterate/kaggle/competitions/sails/v1/sails",
    ]
    assert [line for line in ran.lines if line in steps] == steps
    assert ran.target == "Survived"
    assert not any(key in ran.output for key in (RIGHT, WRONG))
    assert ran.door is not None
    assert ran.door["run_record"].link == f"{PAGE}/data?select=train.csv"
    asked.clear()
    assert desk("who survived", PAGE, typed=["yes"]).target == "Survived"
    assert asked == []


def test_nothing_is_said_of_what_was_typed_before_the_question_for_the_key(
    pastes: Callable[..., list[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """It can be the key. The hidden question throws it away by itself."""
    monkeypatch.setattr(cli_module, "_forget_typed_ahead", lambda: pytest.fail("it is shown"))
    pastes(RIGHT)
    assert cli_module._ask_kaggle_key(SAILS, "") == RIGHT


def test_a_refusal_of_kaggle_goes_where_every_other_one_goes(desk: _Desk, races: Sails) -> None:
    ran = CliRunner().invoke(app, ["run", "who survived", PAGE])
    where = "make a key on https://www.kaggle.com/settings/api and set it as KAGGLE_API_TOKEN"
    assert (ran.exit_code, where in ran.stderr, where in ran.stdout) == (2, True, False)


def test_enter_in_place_of_a_key_starts_nothing(
    desk: _Desk, races: Sails, pastes: Callable[..., list[str]]
) -> None:
    pastes("")
    ran = desk("who survived", PAGE, typed=[])
    assert (ran.exit_code, ran.door, races.downloads()) == (1, None, [])


def test_a_script_without_a_key_stops_with_the_steps(desk: _Desk, races: Sails) -> None:
    ran = desk("predict survived", PAGE)
    assert (ran.exit_code, ran.door) == (2, None)
    assert "make a key on https://www.kaggle.com/settings/api" in _error(ran)


def test_an_address_and_a_path_to_copy_are_not_broken_by_the_width_of_the_screen(
    desk: _Desk,
    races: Sails,
    pastes: Callable[..., list[str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cli_module.console, "_width", 40, raising=False)
    pastes(RIGHT)
    races.joined = False
    ran = desk("who survived", PAGE, typed=[])
    assert (ran.exit_code, ran.door) == (2, None)
    assert f"  1. Join it and accept its rules: {PAGE}/rules" in ran.lines
    page = "https://www.kaggle.com/settings/api"
    assert f'  2. Make a key, "Generate New Token": {page}' in ran.lines
    assert f"yet. Open {PAGE}/rules, join it and accept its rules. Then type" in ran.output
    assert "Invalid value" not in ran.output  # a box around it goes by another width
    races.joined = True
    ran = desk("who survived", PAGE, typed=["yes"])
    assert "its files lie in ~/.cache/iterate/kaggle/competitions/sails/v1/sails" in ran.lines
    assert "type: main is accuracy." in [line.strip() for line in ran.lines]
    told = f"{CALLED} Categorization Accuracy. To judge the tries by it, add: --metric accuracy"
    assert told in desk("predict survived", PAGE).lines


def test_nobody_is_sent_to_join_a_competition_that_holds_no_table(
    desk: _Desk, races: Sails, monkeypatch: pytest.MonkeyPatch
) -> None:
    has(monkeypatch, KAGGLE_API_TOKEN=RIGHT)
    races.joined = False
    races.sails({"train.json": b"[]"})
    line = _error(desk("who survived", PAGE, typed=[]))
    assert ("sails: there is no CSV" in line, "join" in line) == (True, False), line


def _judging(ran: _Ran) -> list[str]:
    """What each screen on the scores says of Kaggle's own, on one line."""
    each = [" ".join(part.split()) for part in ran.output.split("How every try will be")[1:]]
    end = ", not your score on Kaggle."
    return [part[part.index("kaggle Kaggle's") + 7 :].split(end)[0] + end for part in each]


CALLED = "Kaggle's score for this competition is called"
OWN = "A score here is on rows that this run holds back, not your score on Kaggle"


def test_the_question_says_how_kaggle_judges_and_what_to_type_for_it(
    desk: _Desk, races: Sails, monkeypatch: pytest.MonkeyPatch
) -> None:
    has(monkeypatch, KAGGLE_API_TOKEN=RIGHT)
    ran = desk("who survived", PAGE, typed=["main is accuracy", "yes"])
    one = f"{CALLED} Categorization Accuracy"
    assert _judging(ran) == [
        f"{one}. To judge the tries by it, type: main is accuracy. {OWN}.",
        f"{one}, and this run goes by it too. {OWN}.",
    ]
    assert ran.door is not None
    assert ran.door["judge"].evals.main == "accuracy"
    assert "goes by it too" in _judging(desk(PAGE, "--metric", "accuracy", typed=["yes", "yes"]))[0]


@pytest.mark.parametrize(
    ("judge", "line", "said"),
    [
        ("QuadraticWeightedKappa", "who survived", "iterate does not know which of its own that"),
        ("F1 Score", "who survived", "iterate does not know which of its own that"),
        (
            "Categorization Accuracy",
            "predict fare",
            "this run cannot go by it: 'accuracy' is a classification metric but the target looks "
            "like regression",
        ),
    ],
)
def test_a_score_that_this_run_cannot_go_by_is_not_offered(
    desk: _Desk, races: Sails, monkeypatch: pytest.MonkeyPatch, judge: str, line: str, said: str
) -> None:
    has(monkeypatch, KAGGLE_API_TOKEN=RIGHT)
    races.judge = judge
    races.sails({"train.csv": _csv(_passengers())})
    (told,) = _judging(desk(line, PAGE, typed=["yes"]))
    assert told.startswith(f"{CALLED} {judge}, and {said}")
    assert told.endswith(f". {OWN}.")


@pytest.mark.parametrize(
    ("judge", "line", "way", "then"),
    [
        ("Multiclass Loss", "predict trip", "labels", "main is log_loss"),
        ("Root Mean Squared Error", "predict pclass", "numbers", "main is rmse"),
    ],
)
def test_whole_numbers_that_kaggle_reads_the_other_way_can_be_read_so(
    desk: _Desk,
    races: Sails,
    monkeypatch: pytest.MonkeyPatch,
    judge: str,
    line: str,
    way: str,
    then: str,
) -> None:
    has(monkeypatch, KAGGLE_API_TOKEN=RIGHT)
    races.judge, frame = judge, _passengers(800)
    races.sails({"train.csv": _csv(frame.assign(Trip=[n * 7 % 38 for n in range(800)]))})
    its = line.removeprefix("predict ").capitalize()
    first, second, *_ = _judging(desk(line, PAGE, typed=[f"as {way}", "yes"]))
    takes = f"{CALLED} {judge}, which takes {its} as {way}. For that, "
    assert first == f"{takes}type: as {way}. {OWN}."
    assert f"type: {then}. " in second or "and this run goes by it too. " in second
    name = then.removeprefix("main is ")
    assert f"{takes}add: --metric {name}" in desk(line, PAGE).lines
    told = desk(line, PAGE, "--metric", name).lines
    assert f"{CALLED} {judge}, and this run goes by it too" in told


@pytest.mark.parametrize(
    ("judge", "metric"),
    [("Mean Absolute Error", "mean_absolute_error"), ("Mean Squared Error", "mse")],
)
def test_another_name_of_the_same_score_is_the_same_score(
    desk: _Desk, races: Sails, monkeypatch: pytest.MonkeyPatch, judge: str, metric: str
) -> None:
    has(monkeypatch, KAGGLE_API_TOKEN=RIGHT)
    races.judge = judge
    races.sails({"train.csv": _csv(_passengers())})
    ran = desk("predict fare", PAGE, "--metric", metric)
    assert f"{CALLED} {judge}, and this run goes by it too" in ran.lines


def test_a_prompt_run_is_not_told_to_go_by_probabilities(
    desk: _Desk, races: Sails, monkeypatch: pytest.MonkeyPatch
) -> None:
    has(monkeypatch, KAGGLE_API_TOKEN=RIGHT)
    races.judge = "Roc Auc Score"
    races.sails({"train.csv": _csv(_tweets())})
    assert (
        f"{CALLED} Roc Auc Score, and this run cannot go by it: 'roc_auc' needs probabilities, "
        "which a prompt run cannot produce. Pick a label metric such as f1, accuracy or f1_macro"
    ) in desk(PAGE, "--target", "label", *_IRONY).lines
    # Reading whole numbers as labels helps none either.
    shutil.rmtree(userconfig.cache_dir() / "kaggle")
    stars = _tweets()
    races.sails({"train.csv": _csv(stars.assign(label=[n % 38 for n in range(len(stars))]))})
    lines = desk(PAGE, "--target", "label", *_IRONY).lines
    told = f"{CALLED} Roc Auc Score, and this run cannot go by it: 'roc_auc' is a classification"
    assert any(line.startswith(told) for line in lines)


def test_of_a_column_that_the_competition_does_not_ask_for_its_score_says_nothing(
    desk: _Desk, races: Sails, monkeypatch: pytest.MonkeyPatch
) -> None:
    has(monkeypatch, KAGGLE_API_TOKEN=RIGHT)
    ran = desk("who survived", PAGE, typed=["predict Pclass", "predict Survived", "no"])
    shown = ran.output.split("What this run predicts")[1:]
    assert [CALLED in part for part in shown] == [True, False, True]


def test_a_script_is_told_the_flag_for_kaggles_score(
    desk: _Desk, races: Sails, monkeypatch: pytest.MonkeyPatch
) -> None:
    has(monkeypatch, KAGGLE_API_TOKEN=RIGHT)
    told = f"{CALLED} Categorization Accuracy"
    way = "To judge the tries by it, add: --metric accuracy"
    both = [f"{told}. {way}", OWN]
    for ran in (desk("predict survived", PAGE), desk("predict survived", PAGE, "--yes", typed=[])):
        assert [line for line in ran.lines if line in both] == both
    lines = desk("predict survived", PAGE, "--metric", "accuracy").lines
    assert f"{told}, and this run goes by it too" in lines
    # A competition that does not say is no reason to stop, and nor is a dataset.
    races.judge = None
    assert CALLED not in desk("predict survived", PAGE).output
    races.holds({"train.csv": _csv(_passengers())})
    other = desk("predict survived", "https://www.kaggle.com/datasets/ann/churn")
    assert (other.exit_code, CALLED in other.output) == (0, False)


def test_the_commands_for_a_competition_hold_its_link(
    desk: _Desk, races: Sails, monkeypatch: pytest.MonkeyPatch
) -> None:
    has(monkeypatch, KAGGLE_API_TOKEN=RIGHT)
    ran = desk("who survived", PAGE)
    first = _commands(ran)[0]
    assert first == ["--data", PAGE, "--target", "Survived"]
    assert desk(*first).target == "Survived"


@pytest.mark.parametrize(
    ("words", "name"),
    [
        ("Categorization Accuracy", "accuracy"),
        ("Accuracy Score", "accuracy"),
        ("Area Under Receiver Operating Characteristic Curve", "roc_auc"),
        ("Roc Auc Score", "roc_auc"),
        ("sklearn_roc_auc_score", "roc_auc"),
        ("Root Mean Squared Logarithmic Error", "root_mean_squared_log_error"),
        ("Root Mean Squared Error", "rmse"),
        ("Mean Squared Error", "rmse"),
        ("Mean Absolute Error", "mae"),
        ("Multiclass Loss", "log_loss"),
        ("Log Loss", "log_loss"),
        ("F-Score (Micro)", "f1_micro"),
        ("F-Score (Macro)", "f1_macro"),
        ("R^2 score (coefficient of determination)", "r2"),
        ("R2 Score", "r2"),
        ("Matthews Corrcoef", "matthews_corrcoef"),
        ("Matthews correlation coefficient", "matthews_corrcoef"),
        ("PearsonCorrelationCoefficient", "pearson"),
        ("SpearmanR", "spearman"),
        ("Mean Squared Log Error", "root_mean_squared_log_error"),
        ("Jaccard", ""),
        ("F1 Score", ""),
        ("QuadraticWeightedKappa", ""),
        ("Mean Columnwise Area Under Receiver Operating Characteristic Curve", ""),
        ("MAP@{K}", ""),
        ("", ""),
    ],
)
def test_kaggles_words_for_a_score_are_known(words: str, name: str) -> None:
    assert known_as(words) == name


def test_config_says_where_a_key_lies_and_never_what_it_is(
    sails: Sails, monkeypatch: pytest.MonkeyPatch
) -> None:
    shown = CliRunner().invoke(app, ["config"]).output
    assert "kaggle key: none, a competition asks for one" in shown
    has(monkeypatch, KAGGLE_API_TOKEN=RIGHT)
    userconfig.save_kaggle_key(WRONG)
    shown = CliRunner().invoke(app, ["config"]).output
    assert "kaggle key: from KAGGLE_API_TOKEN or ~/.config/iterate/config.toml" in shown
    assert not any(key in shown for key in (RIGHT, WRONG, RIGHT[-4:]))


def test_a_stop_at_the_key_is_a_stop(
    desk: _Desk, races: Sails, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli_module, "_ask_secret", lambda question: stop())
    assert desk("who survived", PAGE, typed=[]).exit_code == 130


def test_a_crash_shows_no_key_with_an_older_typer_either() -> None:
    """Today's typer leaves the locals out by itself, so only the code can say it."""
    assert "pretty_exceptions_show_locals=False" in Path(cli_module.__file__).read_text()
