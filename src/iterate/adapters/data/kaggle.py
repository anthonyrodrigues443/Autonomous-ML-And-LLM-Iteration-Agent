"""A link to data on Kaggle, and the folder it comes to.

``link_of`` reads an address, ``look`` asks what is behind it, names and sizes only, and ``fetch``
brings it: one archive, checked, unpacked beside its place and renamed in one step, so half a
download is never used. Only the interface behind Kaggle's own tools is asked, never a page of the
site. It answers a download with a signed address at Google's storage. Whoever has that address can
read the data, so it gets into no message, no log and no file. A competition opens with a key of
Kaggle alone. That one goes to www.kaggle.com and nowhere else, not to the storage either.
"""

from __future__ import annotations

import base64
import contextlib
import errno
import hashlib
import json
import logging
import math
import os
import platform
import re
import shlex
import shutil
import time
import zipfile
import zlib
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import parse_qs, quote, urlsplit

import httpx

from iterate import userconfig
from iterate.config import get_settings

if TYPE_CHECKING:
    from collections.abc import Callable, Generator
    from io import BufferedRandom

SITE = "https://www.kaggle.com"
API = f"{SITE}/api/v1"
TIMEOUT = httpx.Timeout(30.0, connect=10.0)
# How long a run waits to hear of a newer version of what it has.
SHORT = httpx.Timeout(3.0)
# What stays free on the disk beside the archive and what is in it: the run writes too.
ROOM = 10**9
# Seconds between two lines on something that takes long.
EVERY = 15.0
# Each file that comes gets a time on the full hour, in nanoseconds. One that was changed or put
# there since has another.
HOUR = 3_600 * 10**9
# Kaggle gives no more names at a time, and behind all these pages a list is not read on.
PAGE, PAGES = 200, 10

_ADDRESS = re.compile(
    r"[a-z][a-z0-9+.-]*://\S+|(www\.)?kaggle\.com([/?#]\S*)?|www\.[^\s/]+/\S*", re.IGNORECASE
)
_NAME = re.compile(r"[a-z0-9][a-z0-9_-]*")
# The first words of an address that are not the name of an owner, and what they lead to.
_PAGES = {
    "code": "a notebook",
    "kernels": "a notebook",
    "notebooks": "a notebook",
    "models": "a model",
    "organizations": "a profile",
    **dict.fromkeys(("c", "competitions", "datasets", "discussions", "benchmarks"), "a page"),
    **dict.fromkeys(("account", "docs", "learn", "search", "settings", "t"), "a page"),
}
# What comes after the name of a person on the tabs of a profile.
_TABS = {"code", "competitions", "datasets", "discussion", "followers", "models", "notebooks"}
_STORAGE = "Google's storage, where Kaggle keeps its data,"
# The folder beside a dataset where its photos lie as a run reads them. No dataset can have a dot.
PHOTOS = re.compile(r"photos\.\d+")
# Where a user makes a key.
KEYS = f"{SITE}/settings/api"


class KaggleError(ValueError):
    """Why a link gave no data, in words for the user. Never a signed address, never a key."""


class _ClosedError(KaggleError):
    """Kaggle does not open it to whoever asks."""


@dataclass(frozen=True)
class Key:
    """What is sent with a question to Kaggle, and where it was found."""

    sent: str = field(repr=False)
    where: str


@dataclass(frozen=True)
class Link:
    """What an address leads to. ``ref`` is the owner/slug of a dataset or the slug of a
    competition, ``file`` and ``version`` are what the address picks of it."""

    kind: Literal["datasets", "competitions"]
    ref: str
    file: str = ""
    version: int | None = None

    @property
    def slug(self) -> str:
        return self.ref.rsplit("/", 1)[-1]

    @property
    def page(self) -> str:
        """The address to show."""
        return f"{SITE}/{self.kind}/{self.ref}"

    @property
    def address(self) -> str:
        """The address to type again, with the version and the file it picks."""
        version = f"/versions/{self.version}" if self.version else ""
        file = f"?select={quote(self.file, safe='')}" if self.file else ""
        if file and self.kind == "competitions":
            file = f"/data{file}"
        return f"{self.page}{version}{file}"


@dataclass(frozen=True)
class Found:
    """What is behind a link. ``files`` are the names and the bytes, by Kaggle's list, of which
    ``cut`` says that it goes on, or from the disk where the data is ``here``. ``newer`` is a
    version that came out since. ``score``: how Kaggle judges a competition, in its words. ``key``:
    what opened it, None for what is open to everybody. ``copies``: how often the run copies what is
    unpacked. ``download`` and ``md5`` are of the archive, and only ``fetch`` asks for it."""

    link: Link
    version: int
    files: tuple[tuple[str, int], ...]
    unpacked: int
    home: Path
    here: bool
    newer: int | None = None
    score: str = ""
    key: Key | None = None
    cut: bool = False
    copies: int = 0
    download: int = 0
    md5: str = ""

    @property
    def called(self) -> str:
        """Of a competition's data Kaggle tells no version."""
        version = "" if self.link.kind == "competitions" else f", version {self.version}"
        return f"{self.link.slug}{version}"


def link_of(word: str) -> Link | None:
    """The dataset or the competition an address leads to, whichever tab of it was open, or None
    for a word that is no web address. Raises KaggleError for every other address."""
    word = word.strip().strip("<>\"'")
    if not _ADDRESS.fullmatch(word):
        return None
    try:
        url = urlsplit(word if "://" in word else f"https://{word}")
    except ValueError:
        url = urlsplit("")
    if url.hostname not in ("kaggle.com", "www.kaggle.com"):
        # The host alone: the rest of an address can hold a password or a signature.
        where = f", and this one leads to {url.hostname}" if url.hostname else ""
        raise KaggleError(
            f"iterate reads links of Kaggle only{where}. Download the file and pass its path"
        )
    # A run says to put ?select= behind the link, whatever that ends in, and the last one counts.
    asked = parse_qs(f"{url.query}&{url.fragment}".replace("?", "&"))
    file = asked.get("select", [""])[-1]
    parts = [part.lower() for part in url.path.split("/") if part]
    if parts[:4] == ["api", "v1", "datasets", "download"]:  # the line for curl on a dataset's page
        parts[:4] = ["datasets"]
    elif len(parts) > 1 and parts[0] not in _PAGES and parts[1] not in _TABS:
        parts = ["datasets", *parts]  # the old form, kaggle.com/owner/slug
    match parts:
        case ["datasets", owner, slug, *rest] if _NAME.fullmatch(owner) and _NAME.fullmatch(slug):
            version = asked.get("datasetVersionNumber", [""])[0]  # from the download button
            if len(rest) > 1 and rest[0] in ("versions", "version"):
                version = rest[1]
            number = int(version) if re.fullmatch(r"[1-9][0-9]{0,8}", version) else None
            return Link("datasets", f"{owner}/{slug}", file, number)
        case ["competitions" | "c", slug, *_] if _NAME.fullmatch(slug):
            return Link("competitions", slug, file)
    kind = _PAGES.get(parts[0], "a profile") if parts else "a page"
    raise KaggleError(
        f"this link leads to {kind} on Kaggle, not to a dataset or a competition. Open that one "
        "and copy its address"
    )


def look(
    link: Link,
    *,
    root: Path | None = None,
    ask: Callable[[str], str] | None = None,
    say: Callable[[str], None] = lambda _: None,
) -> Found:
    """What is behind a link, names and sizes only. Data that is here is used as it is and needs
    no network and no key. ``ask``: gets a key from the user, told what was wrong with the last
    one. Kaggle has to take it before it is saved, and ``say`` gets the line on that. Raises
    KaggleError where there is no way to the list of files."""
    root = root or _root()
    if version := link.version or _latest(root, link):
        home = _home(root, link, version)
        if files := _held(home):
            size = sum(size for _, size in files)
            newer, score = _news(link, version)
            return Found(link, version, files, size, home, True, newer, score)
    with _asking() as client:
        # The name first: nobody makes a key for one that is not there.
        score = _score(client, link, say) if link.kind == "competitions" else ""
        (files, cut), key = _opened(client, link, ask, say)
        version = link.version or _newest(client, link, key)
    size, home = sum(size for _, size in files), _home(root, link, version)
    return Found(link, version, files, size, home, False, score=score, key=key, cut=cut)


def fetch(found: Found, *, say: Callable[[str], None]) -> Path:
    """The folder with the tables and the photos of a dataset, downloaded where it is not here.
    ``say`` gets each line for the user. A stop leaves the part that came, and the next call goes
    on from there."""
    home, slug = found.home, found.link.slug
    if found.here:
        _clear(home)
        say(f"{found.called}: here from an earlier run, in {short(home)}")
        if found.newer:
            new = replace(found.link, version=found.newer).address
            way = f"To use it, take this link: {shlex.quote(new)}"
            say(f"Kaggle has version {found.newer} by now. {way}")
        return home
    with _asking() as client:
        download, md5 = _archive(client, _address(client, found.link, found.version, found.key))
    # Kaggle's own sizes can be far too small, and no archive holds less than it weighs.
    size = max(found.unpacked, download)
    found = replace(found, download=download, md5=md5, unpacked=size)
    try:
        home.parent.mkdir(parents=True, exist_ok=True)
        with _part(home).open("a+b") as part:
            try:
                _wait_for_the_other(part, slug, say)
                _clear(home)
                if not _held(home):
                    shutil.rmtree(home, ignore_errors=True)  # an emptied folder is in the way
                    _download(found, part, say)
                    _put_in_place(found, part, say)
            except KeyboardInterrupt:
                came = _size(part.seek(0, os.SEEK_END))
                say(f"stopped at {came} of {_size(found.download)}. {_GOES_ON}")
                raise
            for version in range(1, found.version + 1):  # an older one is of no use any more
                _part(home.parents[1] / f"v{version}" / slug).unlink(missing_ok=True)
    except OSError as exc:
        raise KaggleError(
            f"{slug} cannot be kept in {short(home)}: {exc.strerror or type(exc).__name__}"
        ) from None
    return home


# ─── what is here ─────────────────────────────────────────────────────────


def source_of(*files: Path) -> str:
    """The address of what a link once brought here, with the version and, for one file, that
    file. "" for files from anywhere else, and for one that was written since."""
    with contextlib.suppress(ValueError, IndexError, OSError):
        paths = [file.resolve() for file in files]
        kind, owner, version, slug, *path = paths[0].relative_to(_root().resolve()).parts
        if PHOTOS.fullmatch(slug):  # laid out anew, so its own paths are not Kaggle's
            slug, path = path[0], []
        if all(one.is_dir() or not one.stat().st_mtime_ns % HOUR for one in paths):
            file = "/".join(path) if len(files) == 1 else ""
            if kind == "competitions":
                return Link("competitions", slug, file).address
            return Link("datasets", f"{owner}/{slug}", file, int(version[1:])).address
    return ""


def unpacked_in(folder: Path) -> Path:
    """The folder of the dataset itself, also for the one beside it where its photos lie as a run
    reads them. That one is made anew when the dataset changes, so nobody should work there."""
    laid = PHOTOS.fullmatch(folder.parent.name) and folder.is_relative_to(_root().resolve())
    return folder.parents[1] / folder.name if laid else folder


def _root() -> Path:
    return userconfig.cache_dir() / "kaggle"


def _home(root: Path, link: Link, version: int) -> Path:
    # The slug comes last: the name of the folder gets into a run's records.
    owner = link.ref.split("/")[0]
    return root / link.kind / owner / f"v{version}" / link.slug


def _part(home: Path) -> Path:
    """The file of a download that is not done."""
    return home.with_name(f".{home.name}.part")


def _held(home: Path) -> tuple[tuple[str, int], ...]:
    """The name and the bytes of every file in a folder, but for what a Mac adds to it."""
    return tuple(
        (path.relative_to(home).as_posix(), path.stat().st_size)
        for path in sorted(home.rglob("*"))
        if path.is_file() and not path.name.startswith(".")
    )


def _latest(root: Path, link: Link) -> int | None:
    """The newest version that is here."""
    homes = _home(root, link, 0).parents[1].glob(f"v*/{link.slug}")
    versions = [home.parent.name[1:] for home in homes if _held(home)]
    return max((int(one) for one in versions if one.isdecimal()), default=None)


def _news(link: Link, version: int) -> tuple[int | None, str]:
    """Of data that is here: the newest version on Kaggle, where it is another one, and how Kaggle
    judges a competition. A link that names a version wants that one, and no answer is no reason
    to stop."""
    newest, score = version, ""
    if link.version is None:
        with contextlib.suppress(Exception), _asking(SHORT) as client:
            if link.kind == "competitions":
                score = _score(client, link)
            else:
                for key in [None, *keys_here()]:
                    with contextlib.suppress(_ClosedError):
                        newest = _newest(client, link, key)
                        break
    return newest if newest > version else None, score


# ─── the key ──────────────────────────────────────────────────────────────


def keys_here() -> list[Key]:
    """Every key of Kaggle that is here, in the order they are tried."""
    now = get_settings()
    user = now.kaggle_username or ""
    found: list[tuple[Any, str, str]] = [
        (now.kaggle_api_token, "KAGGLE_API_TOKEN", ""),
        (now.kaggle_key if user else None, "KAGGLE_KEY", user),
    ]
    with contextlib.suppress(userconfig.ConfigError):
        saved = userconfig.load_user_config().get(userconfig.KAGGLE_KEY)
        found.append((saved, short(userconfig.config_path()), ""))
    # Where Kaggle's own tools keep one, the last place on Linux.
    home = Path.home() / ".kaggle"
    new, other = home / "access_token", os.environ.get("KAGGLE_CONFIG_DIR")
    with contextlib.suppress(OSError, ValueError):
        found.append((new.read_text(encoding="utf-8"), short(new), ""))
    for folder in dict.fromkeys(
        (Path(other or home), userconfig.config_dir().with_name("kaggle"))
    ):
        old = folder / "kaggle.json"
        with contextlib.suppress(OSError, ValueError, KeyError, TypeError):
            held = json.loads(old.read_text(encoding="utf-8"))
            found.append((held["key"], short(old), str(held["username"])))
    # One that came out of a file can have the end of its line.
    each = [(str(token or "").strip(), where, user.strip()) for token, where, user in found]
    return [_key(token, where, user=user) for token, where, user in each if _fits(token)]


def _key(token: str, where: str, *, user: str = "") -> Key:
    """A key made today goes alone, an older one with the name of its user."""
    if user:
        return Key(f"Basic {base64.b64encode(f'{user}:{token}'.encode()).decode()}", where)
    return Key(f"Bearer {token}", where)


def _fits(token: str) -> bool:
    """Whether this can be a key: one word of plain letters, or no header takes it."""
    return re.fullmatch(r"[\x21-\x7e]+", token) is not None


def _opened(
    client: httpx.Client,
    link: Link,
    ask: Callable[[str], str] | None,
    say: Callable[[str], None],
) -> tuple[tuple[tuple[tuple[str, int], ...], bool], Key | None]:
    """What ``_files`` gives, and the key that opens it. A dataset is asked for without one first."""
    public, found = link.kind == "datasets", keys_here()
    for key in [*([None] if public else []), *found]:
        with contextlib.suppress(_ClosedError):
            return _files(client, link, key), key
    where = " or ".join(key.where for key in found)
    if public:
        yours = f"make a key on {KEYS} and set it as KAGGLE_API_TOKEN"
        if found:
            yours = f"see that it is open to the key in {where}, or make a new one on {KEYS}"
        raise KaggleError(
            f"Kaggle does not open {link.page}. The link is wrong or the dataset is private, "
            f"Kaggle does not say which. If it is yours, {yours}"
        )
    why = f"Kaggle does not open {link.slug} with the key in {where}" if found else ""
    if ask is None:
        needs = (
            f"{link.slug} is a competition, and Kaggle gives its files only with a key, to people "
            "who joined it"
        )
        raise KaggleError(
            f"{why or needs}. Join it on {link.page}/rules, make a key on {KEYS} and set it as "
            "KAGGLE_API_TOKEN. Then type the same command again"
        )
    where = short(userconfig.config_path())
    while True:
        pasted = ask(why).strip()
        # Kaggle shows a new key in a line for the shell.
        new = re.search(r"KGAT_\w+", pasted)
        token = new[0] if new else pasted
        key = _key(token, where)
        with contextlib.suppress(_ClosedError):
            if _fits(token):
                files = _files(client, link, key)
                try:
                    userconfig.save_kaggle_key(token)
                    say(f"Kaggle took the key. It is saved in {where}")
                except (OSError, ValueError):
                    no = f"It cannot be saved in {where}, so the next run asks for it again"
                    say(f"Kaggle took the key. {no}")
                return files, key
        why = f"Kaggle does not open {link.slug} with that key"


# ─── what Kaggle and its storage host are asked ───────────────────────────


def _client(timeout: httpx.Timeout) -> httpx.Client:
    return httpx.Client(timeout=timeout)


@contextlib.contextmanager
def _asking(timeout: httpx.Timeout = TIMEOUT) -> Generator[httpx.Client, None, None]:
    """A client for both hosts. httpx writes the address of each call to the log, and a signed one
    must not get there, so what it says is kept out meanwhile."""
    loggers = [logging.getLogger(name) for name in ("httpx", "httpcore")]
    levels = [one.level for one in loggers]
    try:
        for one in loggers:
            one.setLevel(logging.WARNING)
        with _client(timeout) as client:
            yield client
    finally:
        for one, level in zip(loggers, levels, strict=True):
            one.setLevel(level)


def _ask(
    client: httpx.Client, link: Link, path: str, key: Key | None = None, **params: int | str
) -> httpx.Response:
    """What Kaggle answers. A redirect is an answer and is not followed."""
    # On this call alone: on the client the key would go to the storage host too.
    head = {"Authorization": key.sent} if key else {}
    try:
        answer = client.get(f"{API}/{path}", params=params, headers=head)
    except httpx.HTTPError as exc:
        raise _silent("Kaggle", exc) from None
    status = answer.status_code
    if status in (200, 302):
        return answer
    if status == 429:
        wait, how = answer.headers.get("retry-after", ""), ". Try again later"
        if wait.isdecimal():
            how = f" {math.ceil(int(wait) / 60)} min. Then type the same command again"
        raise KaggleError(f"Kaggle asks to wait{how}")
    if status == 404 and link.version:
        raise KaggleError(
            f"{link.slug} has no version {link.version}. Take the link without it to get the "
            f"newest one: {link.page}"
        )
    if status == 404 and path.startswith("competitions/get/"):
        raise KaggleError(
            f"Kaggle has no competition called {link.slug}. Open it there and copy its address"
        )
    if status == 403 and "/download-all/" in path:
        sure = "" if "rules" in answer.text else "most likely "
        whose = ""
        if key is not None and len(keys_here()) > 1:
            whose = f" with the account of the key in {key.where}"
        raise KaggleError(
            f"{sure}you have not joined {link.slug} yet{whose}. Open {link.page}/rules, join it "
            "and accept its rules. Then type the same command again"
        )
    if status in (401, 403, 404):
        raise _ClosedError(
            f"Kaggle does not give out the files of {link.slug} (HTTP {status}). See on "
            f"{link.page} whether they can be downloaded, and pass the one you need"
        )
    raise _failed("Kaggle", status)


def _silent(who: str, exc: Exception) -> KaggleError:
    if "CERTIFICATE_VERIFY_FAILED" in str(exc):
        if now := os.environ.get("SSL_CERT_FILE"):
            return KaggleError(
                f"SSL_CERT_FILE names {now}, and no certificate in it vouches for who answers in "
                f"the place of {who} here. Take it out or name the right file. Then type the same "
                "command again"
            )
        return KaggleError(
            f"this network answers in the place of {who} with a certificate that is not trusted "
            f"here. Does it ask for a login first? Open {SITE} in a browser. Behind a company's "
            "proxy, name its certificate file in SSL_CERT_FILE. Then type the same command again"
        )
    return KaggleError(
        f"{who} did not answer ({type(exc).__name__}). Check the network and type the same command "
        "again"
    )


def _failed(who: str, status: int) -> KaggleError:
    return KaggleError(f"{who} answered with an error (HTTP {status}). Try again later")


def _unreadable() -> KaggleError:
    return KaggleError(
        "Kaggle's answer cannot be read. Does this network ask for a login first? Open "
        f"{SITE} in a browser, then type the same command again"
    )


def _read(answer: httpx.Response, pick: Callable[[Any], Any]) -> Any:
    """What ``pick`` takes from an answer."""
    try:
        return pick(answer.json())
    except (AttributeError, KeyError, TypeError, ValueError):
        raise _unreadable() from None


def _files(
    client: httpx.Client, link: Link, key: Key | None = None
) -> tuple[tuple[tuple[str, int], ...], bool]:
    """The name and the bytes of every file, and whether the list goes on behind the last page."""
    found: list[tuple[str, int]] = []
    more: dict[str, int | str] = {"pageSize": PAGE}
    if link.version:
        more["datasetVersionNumber"] = link.version
    what = "data/list" if link.kind == "competitions" else "list"
    for _ in range(PAGES):
        answer = _ask(client, link, f"{link.kind}/{what}/{link.ref}", key, **more)
        files, more["pageToken"] = _read(answer, _names)
        found += files
        if not more["pageToken"]:
            break
    if not found:
        query = (
            ", it can only be queried on Kaggle. Query it there, save the rows you need as a CSV "
            "and pass that file"
        )
        raise KaggleError(f"{link.slug} holds no files{query if link.kind == 'datasets' else ''}")
    return tuple(found), bool(more["pageToken"])


def _names(page: Any) -> tuple[list[tuple[str, int]], str]:
    """One page of a list, and how to ask for the next one, "" where there is none."""
    files = page["datasetFiles"] if "datasetFiles" in page else page["files"]
    found = [(str(one["name"]), int(one.get("totalBytes") or 0)) for one in files]
    return found, page.get("nextPageToken") or ""


def _newest(client: httpx.Client, link: Link, key: Key | None = None) -> int:
    """The version that is the newest one now, 1 for a competition, which has none."""
    if link.kind == "competitions":
        return 1
    answer = _ask(client, link, f"datasets/view/{link.ref}", key)
    newest: int = _read(answer, lambda page: int(page["currentVersionNumber"]))
    return newest


def _score(
    client: httpx.Client, link: Link, say: Callable[[str], None] = lambda _: None
) -> str:
    """How Kaggle judges a competition, in its words. It tells that to everybody, but for a
    private one: that gives "" where no key here opens it, and ``say`` gets a line, for many a
    slip in a name leads to one. Raises where there is none so called."""
    for key in [None, *keys_here()]:
        with contextlib.suppress(_ClosedError):
            answer = _ask(client, link, f"competitions/get/{link.ref}", key)
            return str(_read(answer, lambda page: page.get("evaluationMetric") or ""))
    say(
        f"{link.slug} is open to nobody but its members. If you mean another one, open that on "
        "Kaggle and copy its address"
    )
    return ""


def _address(client: httpx.Client, link: Link, version: int, key: Key | None = None) -> str:
    """The signed address of the archive. It is for the next call only: never show or keep it."""
    if link.kind == "competitions":
        answer = _ask(client, link, f"competitions/data/download-all/{link.ref}", key)
    else:
        path = f"datasets/download/{link.ref}"
        answer = _ask(client, link, path, key, datasetVersionNumber=version)
    address = str(answer.headers.get("location", ""))
    if "://" not in address:
        raise _unreadable()
    return address


def _archive(client: httpx.Client, address: str) -> tuple[int, str]:
    """The size and the md5 of the archive."""
    try:
        answer = client.head(address)
    except (httpx.HTTPError, httpx.InvalidURL) as exc:
        raise _silent(_STORAGE, exc) from None
    size = answer.headers.get("content-length", "")
    if answer.status_code != 200 or not size.isdecimal():
        raise _failed(_STORAGE, answer.status_code)
    hashes = answer.headers.get_list("x-goog-hash", split_commas=True)
    md5 = next((one[4:] for one in hashes if one.startswith("md5=")), "")
    return int(size), md5


# ─── the download ─────────────────────────────────────────────────────────

_GOES_ON = "The same command goes on from there"


def _wait_for_the_other(part: BufferedRandom, slug: str, say: Callable[[str], None]) -> None:
    """Hold the part until it is closed, so two runs never write one download. The second waits
    here and then finds the data. A disk in a network can have no such lock, or one for each
    machine alone."""
    with contextlib.suppress(ImportError, OSError):
        import fcntl

        try:
            fcntl.flock(part, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            say(f"another run downloads {slug}, this one waits for it")
            fcntl.flock(part, fcntl.LOCK_EX)


def _download(found: Found, part: BufferedRandom, say: Callable[[str], None]) -> None:
    """The whole archive in ``part``, which can hold the beginning of it."""
    slug, root = found.link.slug, short(found.home.parents[3])
    have, size = part.seek(0, os.SEEK_END), _size(found.download)
    missing, free = max(found.download - have, 0), shutil.disk_usage(found.home.parent).free
    itself = found.copies * found.unpacked + ROOM
    if missing + found.unpacked + itself > free:
        raise KaggleError(
            f"{slug} does not fit on the disk: it needs {_size(missing)} for the download, "
            f"{_size(found.unpacked)} unpacked and {_size(itself)} for the run itself, and "
            f"{_size(free)} is free in {root}"
        )
    amount = f"{_size(missing)} of {size} still" if have else size
    say(
        f"{found.called}: {amount} to download, {_size(found.unpacked)} on disk, kept in {root}"
    )
    try:
        if missing:
            with _asking() as client:
                address = _address(client, found.link, found.version, found.key)
                _append(client, address, found.download, part, say)
    except httpx.HTTPError as exc:
        came = _size(part.seek(0, os.SEEK_END))
        raise KaggleError(
            f"the download of {slug} stopped at {came} of {size} ({type(exc).__name__}). {_GOES_ON}"
        ) from None
    have = part.seek(0, os.SEEK_END)
    part.seek(0)
    md5 = hashlib.file_digest(part, lambda: hashlib.md5(usedforsecurity=False)).digest()
    if have != found.download or found.md5 not in ("", base64.b64encode(md5).decode()):
        part.truncate(0)
        raise KaggleError(
            f"the download of {slug} came damaged and was thrown away. Type the same command again, "
            "and start no other run on it before this one has its data"
        )


def _append(
    client: httpx.Client, address: str, size: int, part: BufferedRandom, say: Callable[[str], None]
) -> None:
    """Add what the part lacks."""
    have = part.seek(0, os.SEEK_END)
    tell = _now_and_then(say, size, "downloaded")
    with client.stream("GET", address, headers={"Range": f"bytes={have}-"}) as answer:
        if answer.status_code == 200:  # something on the way took the range out: it is all of it
            have = part.truncate(0)
        elif answer.status_code != 206:
            raise _failed(_STORAGE, answer.status_code)
        for piece in answer.iter_raw():
            have += part.write(piece)
            tell(have)
            if have > size:
                break


# ─── the archive ──────────────────────────────────────────────────────────


def half(home: Path) -> Path:
    """The folder that this run makes something in, and no other one on any machine."""
    return home.with_name(f".{home.name}.{platform.node()}.{os.getpid()}")


def _clear(home: Path) -> None:
    """Delete what runs of this machine left that were killed while they made something of this or
    another version. What another machine has there can be in use."""
    mine = half(home)
    for one in home.parents[1].glob(f"v*/{mine.stem}.*"):
        if one.name == mine.name or not _is_running(one.suffix[1:]):
            shutil.rmtree(one, ignore_errors=True)


def _is_running(process: str) -> bool:
    with contextlib.suppress(PermissionError, ValueError):  # of another user, or no number
        try:
            if os.name != "nt":  # there it would stop the process
                os.kill(int(process), 0)
        except ProcessLookupError:
            return False
    return True


def _put_in_place(found: Found, archive: BufferedRandom, say: Callable[[str], None]) -> None:
    """Unpack beside the place, then rename, so the folder is there whole or not at all. An archive
    that is no good is thrown away."""
    link, home, new = found.link, found.home, half(found.home)
    # Not by mkdtemp: it shuts out every other user, and a cache can be for more than one.
    new.mkdir()
    try:
        left = _unpack(archive, new, say)
        if not _held(new):
            only = f", only {_counts(left)}" if left else ""
            raise zipfile.BadZipFile(f"it holds no table and no photos{only}")
        if not _held(home):  # the other one can have been faster
            new.rename(home)
    except (zipfile.BadZipFile, zlib.error, EOFError, RuntimeError, ValueError) as exc:
        archive.truncate(0)
        raise KaggleError(
            f"the archive of {link.slug} cannot be used: {str(exc) or type(exc).__name__}. Download "
            f"it from {link.page}, look into it and pass the file you need"
        ) from None
    finally:
        shutil.rmtree(new, ignore_errors=True)
    if left:
        say(f"left out of {link.slug}: {_counts(left)}. iterate reads .csv, .tsv and photos")


def _unpack(
    archive: BufferedRandom | Path, into: Path, say: Callable[[str], None], *, zips: bool = True
) -> Counter[str]:
    """Write what a run can use into a folder, and count the rest. With ``zips`` one in the archive
    is unpacked too, into a folder with its name. Python's own extract keeps every name inside the
    folder."""
    # Not at the top: it brings pandas, and a link is read before a run loads anything.
    from iterate.adapters.data.linking import IMAGE_SUFFIXES, TABLE_SUFFIXES

    # A .txt is a table where the link names it, and the next link can name another one.
    used = {*TABLE_SUFFIXES, *IMAGE_SUFFIXES, ".txt", *([".zip"] if zips else [])}
    # Of any other method Python takes the whole content into memory, however much it is.
    usual = (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
    wanted: list[zipfile.ZipInfo] = []
    left: Counter[str] = Counter()
    with _zip(archive) as held:
        for one in held.infolist():
            # What a Mac or an editor adds: hidden files, and the folder __MACOSX.
            if one.is_dir() or re.search(r"(^|/)(__MACOSX/|\.[^/])", one.filename):
                continue
            ending = PurePosixPath(one.filename).suffix.lower()
            if one.flag_bits & 1:
                left["with a password"] += 1
            elif ending in used and one.compress_type in usual:
                wanted.append(one)
            else:
                left[ending if re.fullmatch(r"\.\w{1,12}", ending) else "without an ending"] += 1
        need, free = sum(one.file_size for one in wanted), shutil.disk_usage(into).free
        if need + ROOM > free:
            needs = f"unpacked it needs {_size(need)} and {_size(ROOM)} for the run itself"
            raise OSError(errno.ENOSPC, f"{needs}, and {_size(free)} is free on the disk")
        done, tell = 0, _now_and_then(say, need, "unpacked")
        hour = time.time_ns() // HOUR * HOUR
        for one in wanted:
            to = Path(held.extract(one, into))
            with contextlib.suppress(OSError):  # some network disks let nobody set it
                os.utime(to, ns=(hour, hour))
            done += one.file_size
            tell(done)
            if to.suffix.lower() != ".zip":
                continue
            if zipfile.is_zipfile(to):
                folder = Path(re.sub(r"(\.[ct]sv)?\.zip$", "", str(to), flags=re.IGNORECASE))
                folder.mkdir(exist_ok=True)
                left += _unpack(to, folder, say, zips=False)
            else:
                left[".zip"] += 1
            to.unlink()
    return left


def _zip(archive: BufferedRandom | Path) -> zipfile.ZipFile:
    """Kaggle writes names in UTF-8 and does not say so, and Python then reads other signs. A .zip
    in its archive was made by anybody, and its names can be in any old encoding."""
    try:
        return zipfile.ZipFile(archive, metadata_encoding="utf-8")
    except UnicodeDecodeError:
        return zipfile.ZipFile(archive)


# ─── for the screen ───────────────────────────────────────────────────────


def _now_and_then(say: Callable[[str], None], total: int, what: str) -> Callable[[int], None]:
    """Takes how far it is, and says it once in a while."""
    due = time.monotonic() + EVERY

    def tell(done: int) -> None:
        nonlocal due
        if time.monotonic() >= due:
            say(f"{_size(done)} of {_size(total)} {what}")
            due = time.monotonic() + EVERY

    return tell


def _counts(there: Counter[str]) -> str:
    most = [f"{many:,} {what}" for what, many in there.most_common(6)]
    return ", ".join(most) + (" and more" if len(there) > 6 else "")


def _size(count: int) -> str:
    if count >= 10**9:
        return f"{count / 10**9:.1f} GB"
    if count >= 10**5:
        return f"{count / 10**6:.1f} MB"
    return f"{math.ceil(count / 1000)} KB"


def short(path: Path) -> str:
    """A path as a person writes it."""
    home, text = f"{Path.home()}{os.sep}", str(path)
    return f"~{os.sep}{text.removeprefix(home)}" if text.startswith(home) else text


__all__ = [
    "KEYS",
    "PHOTOS",
    "Found",
    "KaggleError",
    "Key",
    "Link",
    "fetch",
    "half",
    "keys_here",
    "link_of",
    "look",
    "short",
    "source_of",
    "unpacked_in",
]
