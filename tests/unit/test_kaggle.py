"""A link to data on Kaggle: what an address means, what stops a run before the download, and that
only a whole archive gets into its place. A stand-in answers as Kaggle and its storage host do;
nothing here reaches the network."""

from __future__ import annotations

import base64
import contextlib
import hashlib
import io
import logging
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
import traceback
import zipfile
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import httpx
import pytest

from iterate import userconfig
from iterate.adapters.data import kaggle
from iterate.adapters.data.kaggle import KaggleError, Link, fetch, link_of, look, source_of

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping

pytestmark = pytest.mark.unit

CSV = b"months,left\n" + b"12,yes\n3,no\n" * 400
CHURN = Link("datasets", "ann/churn")
# Where its data goes, and what came of it after a stop.
CAME, PART = "datasets/ann/v1/churn/churn.csv", "datasets/ann/v1/.churn.part"
# In the signed address. It must show nowhere.
SIGNED = "X-Goog-Signature=f00dfeed"
DENIED = {"code": 403, "message": "Permission 'datasets.get' was denied"}
CONNECTS = kaggle._client


def zipped(files: Mapping[str, bytes], method: int = zipfile.ZIP_DEFLATED) -> bytes:
    """An archive. A name can be one that no honest archive has."""
    made = io.BytesIO()
    with zipfile.ZipFile(made, "w", method) as archive:
        for name, content in files.items():
            one = zipfile.ZipInfo(name)
            one.compress_type = method
            archive.writestr(one, content)
    return made.getvalue()


def turned(archive: bytes, flag: int) -> bytes:
    """An archive of one file with a flag turned: 1 is for a password, 0x800 for a name in UTF-8."""
    made = bytearray(archive)
    for sign, at in ((b"PK\x03\x04", 6), (b"PK\x01\x02", 8)):
        at += made.find(sign)
        flags = int.from_bytes(made[at : at + 2], "little") ^ flag
        made[at : at + 2] = flags.to_bytes(2, "little")
    return bytes(made)


class _Pieces(httpx.SyncByteStream):
    """A body in two halves, with something that happens between them."""

    def __init__(self, body: bytes, between: Callable[[], None]) -> None:
        self._body, self._between = body, between

    def __iter__(self) -> Iterator[bytes]:
        half = len(self._body) // 2
        yield self._body[:half]
        self._between()
        yield self._body[half:]


class Kaggle:
    """The public dataset ann/churn, as Kaggle and its storage host give it out."""

    def __init__(self) -> None:
        self.versions = {1: zipped({"churn.csv": CSV})}
        self.names: list[tuple[str, int | None]] | None = None  # the list, if not the archive's
        self.free = 10**12
        self.asked: list[httpx.Request] = []
        self.between: Callable[[], None] = lambda: None
        self.instead: dict[str, httpx.Response | Exception] = {}  # by a word in the address
        self.sends: httpx.Response | None = None  # for the archive, where it is not what it holds
        self.storage = "https://storage.googleapis.com:443"
        self.tells_md5 = True

    def holds(self, files: Mapping[str, bytes], version: int = 1) -> None:
        self.versions[version] = zipped(files)

    def answer(self, request: httpx.Request) -> httpx.Response:
        self.asked.append(request)
        for word, instead in self.instead.items():
            if word in str(request.url):
                if isinstance(instead, Exception):
                    raise instead
                return instead
        if not request.url.path.startswith("/api/v1/"):
            return self._stored(request)
        what, ref = request.url.path.removeprefix("/api/v1/datasets/").split("/", 1)
        newest = max(self.versions)
        version = int(request.url.params.get("datasetVersionNumber", newest))
        if ref != "ann/churn":
            return httpx.Response(403, json=DENIED)
        if version not in self.versions:
            return httpx.Response(404, json={"code": 404, "message": "Not found"})
        if what == "view":
            return httpx.Response(200, json={"ref": ref, "currentVersionNumber": newest})
        if what == "download":
            address = f"{self.storage}/sets/{version}/archive.zip?{SIGNED}"
            return httpx.Response(302, headers={"location": address, "set-cookie": "ka=1"})
        start = int(request.url.params.get("pageToken") or 0)
        size = int(request.url.params.get("pageSize", 20))
        names = self.names
        if names is None:
            held = zipfile.ZipFile(io.BytesIO(self.versions[version])).infolist()
            names = [(one.filename, one.file_size) for one in held]
        page = [{"name": name, "totalBytes": many} for name, many in names[start : start + size]]
        more = str(start + size) if start + size < len(names) else ""
        return httpx.Response(200, json={"datasetFiles": page, "nextPageToken": more})

    def _stored(self, request: httpx.Request) -> httpx.Response:
        body = self.versions[int(request.url.path.split("/")[2])]
        if request.method == "HEAD":
            told = [("content-length", str(len(body))), ("x-goog-hash", "crc32c=AAAAAA==")]
            md5 = base64.b64encode(hashlib.md5(body).digest()).decode()
            told += [("x-goog-hash", f"md5={md5}")] * self.tells_md5
            return httpx.Response(200, headers=told)
        if self.sends is not None:
            return self.sends
        rest = body[int(request.headers["range"].removeprefix("bytes=").removesuffix("-")) :]
        if not rest:
            return httpx.Response(416)
        length = {"content-length": str(len(rest))}
        return httpx.Response(206, headers=length, stream=_Pieces(rest, self.between))

    def downloads(self) -> list[str]:
        """The ranges that were asked for."""
        return [one.headers["range"] for one in self.asked if "range" in one.headers]


@pytest.fixture
def site(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Kaggle:
    made, usage = Kaggle(), shutil.disk_usage

    def client(timeout: httpx.Timeout) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(made.answer), timeout=timeout)

    monkeypatch.setattr(kaggle, "_client", client)
    monkeypatch.setattr(shutil, "disk_usage", lambda path: usage(path)._replace(free=made.free))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))  # so no path in a line is a short one
    monkeypatch.setattr(kaggle, "keys_here", list)  # whoever runs the tests can have one
    return made


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return tmp_path / "cache" / "kaggle"


@pytest.fixture
def halfway(monkeypatch: pytest.MonkeyPatch) -> list[Callable[[], None]]:
    """What happens, each once, in the middle of unpacking: before a file called b.csv."""
    todo: list[Callable[[], None]] = []
    extract = zipfile.ZipFile.extract

    def slowly(held: zipfile.ZipFile, one: zipfile.ZipInfo, into: Path) -> str:
        if one.filename == "b.csv" and todo:
            todo.pop(0)()
        return extract(held, one, into)

    monkeypatch.setattr(zipfile.ZipFile, "extract", slowly)
    return todo


def brought(root: Path, link: Link = CHURN) -> tuple[Path, list[str]]:
    """The folder that a link comes to, and what the user is told."""
    said: list[str] = []
    return fetch(look(link, root=root), say=said.append), said


def refused(root: Path, link: Link = CHURN) -> str:
    with pytest.raises(KaggleError) as why:
        brought(root, link)
    return str(why.value)


def held(folder: Path) -> dict[str, bytes]:
    """Every file under a folder, hidden ones too."""
    files = (one for one in sorted(folder.rglob("*")) if one.is_file())
    return {one.relative_to(folder).as_posix(): one.read_bytes() for one in files}


def _ended() -> int:
    """The number of a process that is gone."""
    with subprocess.Popen([sys.executable, "-c", ""]) as one:
        return one.pid


def _denied(*_: Any, **__: Any) -> None:
    raise PermissionError(1, "Operation not permitted")


def stop() -> None:
    raise KeyboardInterrupt


def cut() -> None:
    raise httpx.ReadTimeout("")


# ─── What an address means ───────────────────────────────────────────────────


@pytest.mark.parametrize(
    "word",
    [
        "https://www.kaggle.com/datasets/uciml/iris",
        "https://kaggle.com/datasets/uciml/iris/",
        "http://www.kaggle.com:80/datasets/uciml/iris",
        "www.kaggle.com/datasets/uciml/iris",
        "kaggle.com/datasets/uciml/iris",
        "HTTPS://WWW.Kaggle.COM/datasets/UCIML/Iris",
        "https://www.kaggle.com/datasets/uciml/iris/code",
        "https://www.kaggle.com/datasets/uciml/iris/discussion/12345",
        "https://www.kaggle.com/datasets/uciml/iris/versions",
        "https://www.kaggle.com/datasets/uciml/iris/data?utm_source=x&resource=download#about",
        "https://www.kaggle.com/uciml/iris",
        "https://www.kaggle.com/uciml/iris/data",
        "https://www.kaggle.com/api/v1/datasets/download/uciml/iris",
        " <https://www.kaggle.com/datasets/uciml/iris> ",
        "'https://www.kaggle.com/datasets/uciml/iris'",
    ],
)
def test_every_form_that_a_person_copies_leads_to_the_dataset(word: str) -> None:
    link = link_of(word)
    assert link == Link("datasets", "uciml/iris")
    assert (link.slug, link.page) == ("iris", "https://www.kaggle.com/datasets/uciml/iris")


@pytest.mark.parametrize(
    ("tail", "file", "version"),
    [
        ("/data?select=My+first%20table%26more.csv", "My first table&more.csv", None),
        ("?select=chest_xray%2Fcaf%C3%A9.csv", "chest_xray/café.csv", None),
        ("/versions/1", "", 1),
        ("/version/12/data", "", 12),
        ("/versions/2?select=Iris.csv", "Iris.csv", 2),
        ("/download?datasetVersionNumber=3", "", 3),
        ("/versions/latest", "", None),
        ("/versions/0", "", None),
        # What a run says to put behind the link, behind whatever a person copied.
        ("?resource=download?select=a.csv", "a.csv", None),
        ("/data?utm_source=x&resource=download#about?select=a.csv", "a.csv", None),
        ("?datasetVersionNumber=3?select=a.csv", "a.csv", 3),
        ("?select=b?select=b%2Fa.csv", "b/a.csv", None),
        ("/versions/²", "", None),
    ],
)
def test_an_address_can_pick_a_file_and_a_version(tail: str, file: str, version: Any) -> None:
    for start in ("https://www.kaggle.com/datasets", "kaggle.com"):
        assert link_of(f"{start}/uciml/iris{tail}") == Link("datasets", "uciml/iris", file, version)


@pytest.mark.parametrize(
    ("link", "address"),
    [
        (Link("datasets", "uciml/iris"), "datasets/uciml/iris"),
        (
            Link("datasets", "uciml/iris", "b/My table&more +é.csv", 2),
            "datasets/uciml/iris/versions/2?select=b%2FMy%20table%26more%20%2B%C3%A9.csv",
        ),
        (
            Link("competitions", "titanic", "a\n'b'.csv"),
            "competitions/titanic/data?select=a%0A%27b%27.csv",
        ),
    ],
)
def test_the_address_to_type_again_leads_to_the_same_file_and_version(
    link: Link, address: str
) -> None:
    assert link.address == f"https://www.kaggle.com/{address}"
    assert link_of(link.address) == link


@pytest.mark.parametrize("path", ["competitions/titanic/overview", "c/Titanic"])
def test_a_competition_is_known_by_its_long_and_by_its_short_address(path: str) -> None:
    link = link_of(f"https://www.kaggle.com/{path}?select=train.csv")
    assert link == Link("competitions", "titanic", "train.csv")
    assert (link.slug, link.page) == ("titanic", "https://www.kaggle.com/competitions/titanic")


@pytest.mark.parametrize(
    "word",
    [
        "",
        "churn.csv",
        "www.churn.csv",
        "blastchar/telco-customer-churn",
        "data/kaggle.com/churn.csv",
        "C:\\data\\churn.csv",
        "kaggle.company/uciml/iris",
        "which species is this in https://www.kaggle.com/datasets/uciml/iris",
    ],
)
def test_a_word_that_is_no_web_address_is_no_link(word: str) -> None:
    assert link_of(word) is None


@pytest.mark.parametrize(
    ("path", "kind"),
    [
        ("code/alexisbcook/titanic-tutorial", "a notebook"),
        ("kernels/123", "a notebook"),
        ("models/google/gemma", "a model"),
        ("organizations/uciml", "a profile"),
        ("titanic", "a profile"),
        ("uciml/datasets", "a profile"),
        ("discussions/general/12", "a page"),
        ("docs/api", "a page"),
        ("datasets/uciml", "a page"),
        ("datasets/uciml/..%2F..%2Fx", "a page"),
        ("datasets/../iris", "a page"),
        ("competitions", "a page"),
        ("", "a page"),
    ],
)
def test_another_page_of_kaggle_is_called_what_it_is(path: str, kind: str) -> None:
    with pytest.raises(KaggleError) as why:
        link_of(f"https://www.kaggle.com/{path}")
    assert str(why.value) == (
        f"this link leads to {kind} on Kaggle, not to a dataset or a competition. Open that one "
        "and copy its address"
    )


@pytest.mark.parametrize(
    ("word", "host"),
    [
        ("www.example.com/churn.csv", "www.example.com"),
        ("s3://bucket/churn.csv", "bucket"),
        ("https://evil.example/www.kaggle.com/datasets/uciml/iris", "evil.example"),
        ("https://www.kaggle.com.evil.example/datasets/uciml/iris", "www.kaggle.com.evil.example"),
        ("https://www.kaggle.com@evil.example/datasets/uciml/iris", "evil.example"),
        (f"https://me:hunter2@example.com/churn.zip?{SIGNED}", "example.com"),
        ("file:///data/churn.csv", ""),
        ("https://[", ""),
    ],
)
def test_another_site_is_refused_by_the_name_of_its_host_alone(word: str, host: str) -> None:
    with pytest.raises(KaggleError) as why:
        link_of(word)
    where = f", and this one leads to {host}" if host else ""
    assert str(why.value) == (
        f"iterate reads links of Kaggle only{where}. Download the file and pass its path"
    )


# ─── What is known before the download ───────────────────────────────────────


def test_the_names_and_the_sizes_are_known_before_anything_is_downloaded(
    site: Kaggle, root: Path
) -> None:
    found = look(CHURN, root=root)
    assert (found.version, found.here, found.newer) == (1, False, None)
    assert (found.files, found.unpacked) == ((("churn.csv", len(CSV)),), len(CSV))
    assert [one.method for one in site.asked] == ["GET", "GET"]
    assert not root.exists()


def test_the_data_goes_to_the_cache_of_the_user_where_no_other_folder_is_named(
    site: Kaggle,
) -> None:
    assert look(CHURN).home == userconfig.cache_dir() / "kaggle/datasets/ann/v1/churn"


def test_an_archive_never_counts_as_less_than_it_weighs(site: Kaggle, root: Path) -> None:
    site.names = [("churn.csv", 5), ("more.csv", None)]
    site.free = 2 * len(site.versions[1]) + 10**9 - 1
    assert "churn does not fit on the disk" in refused(root)


def test_a_list_is_read_to_its_last_page_but_for_a_very_long_one(site: Kaggle, root: Path) -> None:
    site.names = [(f"{i}.csv", 10) for i in range(1_999)]
    assert look(CHURN, root=root).files == tuple(site.names)
    site.names.append(("last.csv", 10))
    assert (len(look(CHURN, root=root).files), look(CHURN, root=root).cut) == (2_000, False)
    site.names += [(f"{i}.csv", 10) for i in range(1_999, 9_000)]
    site.asked.clear()
    found = look(CHURN, root=root)
    assert (found.files, found.cut) == (tuple(site.names[:2_000]), True)
    assert len([one for one in site.asked if "/list/" in one.url.path]) == 10


def test_a_dataset_without_files_is_refused(site: Kaggle, root: Path) -> None:
    site.names = []
    assert refused(root) == (
        "churn holds no files, it can only be queried on Kaggle. Query it there, save the rows you "
        "need as a CSV and pass that file"
    )


def test_a_wrong_name_and_a_private_dataset_are_one_answer_and_the_line_says_so(
    site: Kaggle, root: Path
) -> None:
    line = (
        "Kaggle does not open https://www.kaggle.com/datasets/ann/none. The link is wrong or the "
        "dataset is private, Kaggle does not say which. If it is yours, make a key on "
        "https://www.kaggle.com/settings/api and set it as KAGGLE_API_TOKEN"
    )
    assert refused(root, Link("datasets", "ann/none")) == line
    assert refused(root, Link("datasets", "ann/none", version=2)) == line
    for status in (401, 404):
        site.instead["ann/none"] = httpx.Response(status)
        assert refused(root, Link("datasets", "ann/none")) == line


def test_a_version_in_the_link_is_the_one_that_is_downloaded(site: Kaggle, root: Path) -> None:
    site.holds({"old.csv": CSV}, version=1)
    site.holds({"new.csv": CSV}, version=2)
    old = Link("datasets", "ann/churn", version=1)
    assert look(old, root=root).files == (("old.csv", len(CSV)),)
    assert held(brought(root, old)[0]) == {"old.csv": CSV}
    assert held(brought(root / "other")[0]) == {"new.csv": CSV}


def test_a_version_that_is_not_there_is_named(site: Kaggle, root: Path) -> None:
    assert refused(root, Link("datasets", "ann/churn", version=7)) == (
        "churn has no version 7. Take the link without it to get the newest one: "
        "https://www.kaggle.com/datasets/ann/churn"
    )


@pytest.mark.parametrize(
    ("word", "error", "line"),
    [
        (
            "/api/v1/",
            "",
            "Kaggle did not answer (ConnectError). Check the network and type the same command "
            "again",
        ),
        (
            "archive.zip",
            "",
            "Google's storage, where Kaggle keeps its data, did not answer (ConnectError). Check "
            "the network and type the same command again",
        ),
        (
            "/api/v1/",
            "[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed: self-signed certificate",
            "this network answers in the place of Kaggle with a certificate that is not trusted "
            "here. Does it ask for a login first? Open https://www.kaggle.com in a browser. Behind "
            "a company's proxy, name its certificate file in SSL_CERT_FILE. Then type the same "
            "command again",
        ),
    ],
    ids=["Kaggle", "its storage", "a certificate"],
)
def test_without_a_network_the_line_says_who_did_not_answer_and_what_helps(
    site: Kaggle, root: Path, word: str, error: str, line: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    site.instead[word] = httpx.ConnectError(error)
    assert refused(root) == line
    monkeypatch.setenv("SSL_CERT_FILE", "")
    assert refused(root) == line
    # The one of the office stops everything at home.
    monkeypatch.setenv("SSL_CERT_FILE", "/etc/office.pem")
    if "certificate" in line:
        line = (
            "SSL_CERT_FILE names /etc/office.pem, and no certificate in it vouches for who answers "
            "in the place of Kaggle here. Take it out or name the right file. Then type the same "
            "command again"
        )
    assert refused(root) == line


@pytest.mark.parametrize(
    ("told", "what"),
    [
        ({"retry-after": "61"}, " 2 min. Then type the same command again"),
        ({"retry-after": "soon"}, ". Try again later"),
        ({}, ". Try again later"),
    ],
)
def test_where_kaggle_asks_to_wait_the_line_says_how_long(
    site: Kaggle, root: Path, told: dict[str, str], what: str
) -> None:
    site.instead["/api/v1/"] = httpx.Response(429, headers=told)
    assert refused(root) == f"Kaggle asks to wait{what}"


def test_an_error_of_kaggle_or_of_its_storage_host_is_told_by_its_number(
    site: Kaggle, root: Path
) -> None:
    line = (
        "Google's storage, where Kaggle keeps its data, answered with an error (HTTP 503). Try "
        "again later"
    )
    site.instead["archive.zip"] = httpx.Response(503, content=b"busy")
    assert refused(root) == line
    site.instead["archive.zip"] = httpx.Response(200)  # without its length
    assert refused(root) == line.replace("503", "200")
    assert not root.exists()
    site.instead.clear()
    site.sends = httpx.Response(503, content=b"busy")
    assert refused(root) == line
    assert held(root) == {PART: b""}
    site.instead["/api/v1/"] = httpx.Response(500)
    assert refused(root) == "Kaggle answered with an error (HTTP 500). Try again later"


@pytest.mark.parametrize(
    ("word", "answer"),
    [
        ("list", httpx.Response(200, text="<html>Sign in to the hotel's network</html>")),
        ("list", httpx.Response(200, json=[])),
        ("list", httpx.Response(200, json={"datasetFiles": [{}], "nextPageToken": ""})),
        ("view", httpx.Response(200, json={})),
        ("download", httpx.Response(302, headers={"location": "/account/login"})),
    ],
)
def test_an_answer_that_is_not_kaggles_is_no_crash(
    site: Kaggle, root: Path, word: str, answer: httpx.Response
) -> None:
    site.instead[f"/datasets/{word}/"] = answer
    assert refused(root) == (
        "Kaggle's answer cannot be read. Does this network ask for a login first? Open "
        "https://www.kaggle.com in a browser, then type the same command again"
    )


# ─── What is here already ────────────────────────────────────────────────────


def test_data_that_is_here_is_used_without_a_network(site: Kaggle, root: Path) -> None:
    home, _ = brought(root)
    site.instead["/"] = httpx.ConnectError("")
    found = look(CHURN, root=root)
    assert (found.version, found.home, found.here, found.newer) == (1, home, True, None)
    assert (found.files, found.download) == ((("churn.csv", len(CSV)),), 0)
    assert brought(root) == (home, [f"churn, version 1: here from an earlier run, in {home}"])


def test_whatever_goes_wrong_while_it_asks_for_a_newer_version_stops_no_run(
    site: Kaggle, root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_client(timeout: httpx.Timeout) -> httpx.Client:
        raise ValueError("Unknown scheme for proxy URL")

    brought(root)
    monkeypatch.setattr(kaggle, "_client", no_client)
    assert look(CHURN, root=root).here


def test_the_next_run_keeps_its_version_and_hears_of_a_newer_one(site: Kaggle, root: Path) -> None:
    picked = Link("datasets", "ann/churn", "b/my churn.csv")
    home, _ = brought(root, picked)
    site.holds({"churn.csv": b"new"}, version=3)
    assert brought(root, picked) == (
        home,
        [
            f"churn, version 1: here from an earlier run, in {home}",
            "Kaggle has version 3 by now. To use it, take this link: "
            "'https://www.kaggle.com/datasets/ann/churn/versions/3?select=b%2Fmy%20churn.csv'",
        ],
    )
    assert site.asked[-1].extensions["timeout"]["connect"] == 3
    assert held(home) == {"churn.csv": CSV}


def test_a_newer_version_that_was_brought_by_its_link_is_the_one_from_then_on(
    site: Kaggle, root: Path
) -> None:
    brought(root)
    for version in (9, 10):
        site.holds({"churn.csv": b"%d" % version}, version)
        brought(root, Link("datasets", "ann/churn", version=look(CHURN, root=root).newer))
        found = look(CHURN, root=root)
        assert (held(found.home), found.newer) == ({"churn.csv": b"%d" % version}, None)
    del site.versions[10]  # its owner took it back
    assert look(CHURN, root=root).newer is None


def test_a_link_with_a_version_that_is_here_asks_nobody(site: Kaggle, root: Path) -> None:
    brought(root)
    site.holds({"churn.csv": b"new"}, version=2)
    site.asked.clear()
    found = look(Link("datasets", "ann/churn", version=1), root=root)
    assert (found.here, found.newer, site.asked) == (True, None, [])


def test_a_folder_that_was_emptied_is_no_data_and_is_filled_again(site: Kaggle, root: Path) -> None:
    brought(root)
    site.holds({"churn.csv": b"new"}, version=2)
    newer = Link("datasets", "ann/churn", version=2)
    home, _ = brought(root, newer)
    (home / "churn.csv").rename(home / ".DS_Store")
    (home / "data").mkdir()
    assert look(CHURN, root=root).version == 1
    assert held(brought(root, newer)[0]) == {"churn.csv": b"new"}


def test_a_file_that_a_link_brought_says_where_it_came_from(
    site: Kaggle, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    page = "https://www.kaggle.com/datasets/ann/churn/versions/2"
    site.holds({"b/my churn.csv": CSV, "test.csv": CSV}, version=2)
    # The home folder can stand on another disk, behind a link of the file system.
    (tmp_path / "disk").mkdir()
    (tmp_path / "cache").symlink_to(tmp_path / "disk")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    home = fetch(look(CHURN), say=lambda line: None)
    one, two = home / "b/my churn.csv", home / "test.csv"
    assert source_of(one) == source_of(one.resolve()) == f"{page}?select=b%2Fmy%20churn.csv"
    assert source_of(one, two) == source_of(home) == page
    for other in (tmp_path / "churn.csv", home.parent, home.parents[2], Path("churn.csv")):
        assert source_of(other) == ""
    assert source_of() == ""


def test_a_file_that_was_written_since_is_not_called_kaggles(
    site: Kaggle, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    site.holds({"train.csv": CSV, "test.csv": CSV, "more.zip": zipped({"b.csv": CSV})})
    home = fetch(look(CHURN), say=lambda line: None)
    train, test, fixed = (home / name for name in ("train.csv", "test.csv", "fixed.csv"))
    for name in ("train.csv", "test.csv", "more/b.csv"):
        pick = name.replace("/", "%2F")
        assert source_of(home / name).endswith(f"/ann/churn/versions/1?select={pick}")
    assert time.time() - train.stat().st_mtime < 3_601
    fixed.write_bytes(CSV)  # a corrected copy, saved where the file lies
    test.write_bytes(CSV)
    assert source_of(train).endswith("?select=train.csv")
    assert source_of(test) == source_of(fixed) == source_of(train, test) == ""
    test.unlink()
    assert source_of(test) == ""


# ─── The download ────────────────────────────────────────────────────────────


def test_a_dataset_comes_whole_and_nothing_else_stays(
    site: Kaggle, root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(root.parents[1]))
    site.names = [("churn.csv", 977_501)]
    home, said = brought(root)
    assert held(root) == {CAME: CSV}
    assert home == root / "datasets/ann/v1/churn"
    assert said == ["churn, version 1: 1 KB to download, 1.0 MB on disk, kept in ~/cache/kaggle"]


def test_whoever_can_open_the_cache_can_open_the_data_in_it(site: Kaggle, root: Path) -> None:
    home, _ = brought(root)
    assert home.stat().st_mode == home.parent.stat().st_mode


def test_a_stop_keeps_what_came_and_the_same_command_goes_on_from_there(
    site: Kaggle, root: Path
) -> None:
    whole = site.versions[1] = zipped({"churn.csv": CSV}, zipfile.ZIP_STORED)
    half = len(whole) // 2
    said: list[str] = []
    site.between = stop
    with pytest.raises(KeyboardInterrupt):
        fetch(look(CHURN, root=root), say=said.append)
    assert said[1:] == ["stopped at 3 KB of 5 KB. The same command goes on from there"]
    assert held(root) == {PART: whole[:half]}

    site.between = lambda: None
    assert "3 KB of 5 KB still to download" in brought(root)[1][0]
    assert site.downloads() == ["bytes=0-", f"bytes={half}-"]
    assert held(root) == {CAME: CSV}


def test_a_download_that_is_cut_keeps_what_came_and_says_how_far_it_got(
    site: Kaggle, root: Path
) -> None:
    site.between = cut
    assert refused(root) == (
        "the download of churn stopped at 1 KB of 1 KB (ReadTimeout). The same command goes on "
        "from there"
    )
    assert held(root) == {PART: site.versions[1][: len(site.versions[1]) // 2]}


@pytest.mark.parametrize("now", [CSV[:-9], b"new"], ids=["as long", "shorter than what came"])
def test_where_the_archive_was_replaced_after_a_stop_what_came_is_thrown_away(
    site: Kaggle, root: Path, now: bytes
) -> None:
    site.versions[1] = zipped({"churn.csv": CSV}, zipfile.ZIP_STORED)
    site.between = cut
    refused(root)
    site.between = lambda: None
    site.versions[1] = zipped({"churn.csv": now}, zipfile.ZIP_STORED)
    assert "came damaged and was thrown away" in refused(root)
    assert held(brought(root)[0]) == {"churn.csv": now}


def test_what_came_of_an_older_version_goes_when_a_newer_one_is_here(
    site: Kaggle, root: Path
) -> None:
    site.between = cut
    refused(root)
    site.between = lambda: None
    site.holds({"churn.csv": b"new"}, version=2)
    site.holds({"churn.csv": b"newest"}, version=3)
    newest = root / "datasets/ann/v3/.churn.part"  # another run can be at it
    newest.parent.mkdir()
    newest.write_bytes(b"its")
    assert held(brought(root, replace(CHURN, version=2))[0]) == {"churn.csv": b"new"}
    assert [*held(root)] == ["datasets/ann/v2/churn/churn.csv", "datasets/ann/v3/.churn.part"]


def test_something_on_the_way_that_drops_the_range_and_the_md5_does_no_harm(
    site: Kaggle, root: Path
) -> None:
    site.tells_md5 = False
    site.between = cut
    refused(root)
    site.sends = httpx.Response(200, stream=_Pieces(site.versions[1], lambda: None))
    assert held(brought(root)[0]) == {"churn.csv": CSV}


@pytest.mark.parametrize("wrong", ["less", "more", "other bytes"])
def test_a_download_that_came_damaged_is_thrown_away(site: Kaggle, root: Path, wrong: str) -> None:
    body = site.versions[1]
    site.tells_md5 = wrong == "other bytes"
    body = {"less": body[:-1], "more": body + b"?", "other bytes": body[:-1] + b"?"}[wrong]
    site.sends = httpx.Response(206, stream=_Pieces(body, lambda: None))
    assert refused(root) == (
        "the download of churn came damaged and was thrown away. Type the same command again, and "
        "start no other run on it before this one has its data"
    )
    # The empty file has to stay: a run that waits holds its place by it.
    assert held(root) == {PART: b""}


def test_a_body_without_an_end_does_not_fill_the_disk(site: Kaggle, root: Path) -> None:
    sent: list[int] = []

    def endless() -> Iterator[bytes]:
        while len(sent) < 1_000:
            sent.append(1_000)
            yield bytes(1_000)

    site.sends = httpx.Response(206, content=endless())
    assert "came damaged" in refused(root)
    assert len(sent) <= len(site.versions[1]) // 1_000 + 2


def test_a_big_dataset_says_now_and_then_how_far_it_is(
    site: Kaggle, root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = iter(range(0, 10_000, 9))
    monkeypatch.setattr(kaggle, "time", SimpleNamespace(time_ns=time.time_ns, monotonic=lambda: next(clock)))
    monkeypatch.setattr(kaggle, "_size", str)
    site.holds({"a.csv": CSV, "b.csv": CSV})
    size, files = len(site.versions[1]), 2 * len(CSV)
    assert brought(root)[1][1:] == [
        f"{size} of {size} downloaded",
        f"{files} of {files} unpacked",
    ]


def test_a_dataset_that_does_not_fit_on_the_disk_is_refused_with_every_number(
    site: Kaggle, root: Path
) -> None:
    site.names = [("churn.csv", 3 * 10**9)]
    site.instead["archive.zip"] = httpx.Response(200, headers={"content-length": str(5 * 10**8)})
    site.free = 45 * 10**8 - 1
    assert refused(root) == (
        "churn does not fit on the disk: it needs 500.0 MB for the download, 3.0 GB unpacked and "
        f"1.0 GB for the run itself, and 4.5 GB is free in {root}"
    )
    assert not site.downloads()


def test_what_came_before_a_stop_needs_no_room_again(site: Kaggle, root: Path) -> None:
    site.between = cut
    refused(root)
    site.between = lambda: None
    size = len(site.versions[1])
    site.free = size - size // 2 + len(CSV) + 10**9 - 1
    assert "does not fit on the disk" in refused(root)
    site.free += 1
    assert held(brought(root)[0]) == {"churn.csv": CSV}


@pytest.mark.parametrize("stopped", [False, True], ids=["ends", "is stopped"])
def test_a_second_run_waits_until_the_first_one_ends_and_goes_on_from_there(
    site: Kaggle, root: Path, stopped: bool
) -> None:
    found = look(CHURN, root=root)
    waits, said, homes = threading.Event(), list[str](), list[Path]()

    def say(line: str) -> None:
        said.append(line)
        waits.set()

    second = threading.Thread(target=lambda: homes.append(fetch(found, say=say)))

    def between() -> None:
        site.between = lambda: None
        second.start()
        assert waits.wait(10)
        if stopped:
            stop()

    site.between = between
    with contextlib.suppress(KeyboardInterrupt):
        fetch(found, say=lambda line: None)
    second.join(10)
    assert said[0] == "another run downloads churn, this one waits for it"
    rest = [f"bytes={len(site.versions[1]) // 2}-"] if stopped else []
    assert site.downloads() == ["bytes=0-", *rest]
    assert homes == [found.home]
    assert held(root) == {CAME: CSV}


def test_a_run_that_cannot_see_the_other_one_takes_nothing_from_it(
    site: Kaggle,
    root: Path,
    halfway: list[Callable[[], None]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two containers can share the disk and the name of the machine, each with processes of its
    own. The lock holds for both."""
    site.holds({"a.csv": CSV, "b.csv": CSV})
    found = look(CHURN, root=root)
    monkeypatch.setattr(kaggle, "_is_running", lambda process: False)
    waits, homes = threading.Event(), list[Path]()
    second = threading.Thread(
        target=lambda: homes.append(fetch(found, say=lambda line: waits.set()))
    )

    def starts() -> None:
        second.start()
        assert waits.wait(10)

    halfway.append(starts)
    fetch(found, say=lambda line: None)
    second.join(10)
    assert homes == [found.home]
    assert held(found.home) == {"a.csv": CSV, "b.csv": CSV}


def test_data_that_another_run_brought_meanwhile_is_taken_and_needs_no_room(
    site: Kaggle, root: Path
) -> None:
    found = look(CHURN, root=root)
    brought(root)
    site.free = 0
    assert fetch(found, say=lambda line: None) == found.home
    assert len(site.downloads()) == 1
    assert held(root) == {CAME: CSV}


@pytest.mark.parametrize("stopped", [False, True], ids=["ends", "is stopped"])
@pytest.mark.parametrize("lock", ["none", "for one machine"])
@pytest.mark.parametrize("where", ["this machine", "another machine"])
def test_where_no_lock_holds_another_run_at_the_same_time_does_no_harm(
    site: Kaggle,
    root: Path,
    halfway: list[Callable[[], None]],
    monkeypatch: pytest.MonkeyPatch,
    stopped: bool,
    lock: str,
    where: str,
) -> None:
    def flock(*_: Any) -> None:
        if lock == "none":
            raise OSError(45, "Operation not supported")

    def another() -> None:
        with monkeypatch.context() as its, contextlib.suppress(KeyboardInterrupt):
            # Process 1 runs on every machine, and a number of ours can be nobody's there.
            its.setattr(os, "getpid", lambda: 1 if where == "this machine" else gone)
            if where == "another machine":
                its.setattr(platform, "node", lambda: "other.local")
            fetch(found, say=lambda line: None)

    gone = _ended()
    monkeypatch.setattr(pytest.importorskip("fcntl"), "flock", flock)
    site.holds({"a.csv": CSV, "b.csv": CSV})
    found = look(CHURN, root=root)
    halfway += [another, stop] if stopped else [another]
    assert held(fetch(found, say=lambda line: None)) == {"a.csv": CSV, "b.csv": CSV}
    assert len(held(root)) == 2


def test_a_cache_that_cannot_be_written_is_told(site: Kaggle, root: Path) -> None:
    (root / "datasets").mkdir(parents=True)
    (root / "datasets/ann").write_text("a file in the way")
    assert refused(root).startswith(f"churn cannot be kept in {root}/datasets/ann/v1/churn: ")


# ─── The archive ─────────────────────────────────────────────────────────────


def test_tables_photos_and_text_are_kept_and_the_rest_is_counted(site: Kaggle, root: Path) -> None:
    names = ("a.csv", "b/B.TSV", "b/c.JPG", "d.webp", "e.txt")
    kept = {name: name.encode() for name in names}
    others = ("f.pkl", "g.xlsx", "h.xlsx", "i", "j.\x1b[31m", "k.md", "l.py", "m.json", "n.db")
    site.holds({**kept, **dict.fromkeys(others, b"x")})
    home, said = brought(root)
    assert held(home) == kept
    assert said[1:] == [
        "left out of churn: 2 .xlsx, 2 without an ending, 1 .pkl, 1 .md, 1 .py, 1 .json and more. "
        "iterate reads .csv, .tsv and photos"
    ]


def test_what_a_mac_or_an_editor_adds_is_left_out_without_a_word(site: Kaggle, root: Path) -> None:
    added = ("__MACOSX/churn.csv", "._churn.csv", ".hidden/a.csv", "a/.ipynb_checkpoints/b.csv")
    site.holds({"./churn.csv": CSV, "a/": b"", **dict.fromkeys(added, b"x")})
    home, said = brought(root)
    assert held(home) == {"churn.csv": CSV}
    assert len(said) == 1


@pytest.mark.parametrize("name", ["../out.csv", "a/../../out.csv", "{}/out.csv", "..\\out.csv"])
def test_a_name_that_leads_outside_writes_nothing_there(
    site: Kaggle, root: Path, tmp_path: Path, name: str
) -> None:
    files = {"churn.csv": CSV, name.format(tmp_path): b"evil"}
    site.holds({**files, "more.zip": zipped(files)})
    home, _ = brought(root)
    assert {CAME, CAME.replace("churn.csv", "more/churn.csv")} <= {*held(root)}
    assert len(held(tmp_path)) == len(held(home))


def test_a_zip_in_the_archive_is_unpacked_into_a_folder_with_its_name(
    site: Kaggle, root: Path
) -> None:
    deepest = zipped({"no.csv": CSV})
    site.holds(
        {
            "churn.csv": CSV,
            "churn.csv.zip": zipped({"churn.csv": CSV}),
            "b/Photos/1.jpg": b"1",
            "b/Photos.ZIP": zipped({"2.jpg": b"2", "notes.md": b"x", "deeper.zip": deepest}),
        }
    )
    home, said = brought(root)
    assert held(home) == {
        "b/Photos/1.jpg": b"1",
        "b/Photos/2.jpg": b"2",
        "churn.csv": CSV,
        "churn/churn.csv": CSV,
    }
    assert said[1].startswith("left out of churn: 1 .md, 1 .zip. ")


def test_a_zip_in_it_that_cannot_be_opened_stops_nothing(site: Kaggle, root: Path) -> None:
    locked = turned(zipped({"secret.csv": CSV}), 1)
    site.holds({"churn.csv": CSV, "none.zip": b"", "other.zip": b"Rar!", "locked.zip": locked})
    home, said = brought(root)
    assert held(home) == {"churn.csv": CSV}
    assert said[1].startswith("left out of churn: 2 .zip, 1 with a password. ")


def test_a_zip_in_it_can_hold_names_in_an_old_encoding(site: Kaggle, root: Path) -> None:
    """Python reads other signs then, and it is the same photo."""
    site.holds({"photos.zip": zipped({"XY/1.jpg": b"1"}).replace(b"XY", b"\xce\xf7")})
    assert [*held(brought(root)[0]).values()] == [b"1"]


def test_a_file_that_python_would_unpack_in_memory_is_left_out(site: Kaggle, root: Path) -> None:
    site.holds({"churn.csv": CSV, "rare.zip": zipped({"a.csv": CSV}, zipfile.ZIP_LZMA)})
    home, said = brought(root)
    assert held(home) == {"churn.csv": CSV}
    assert said[1].startswith("left out of churn: 1 .csv. ")


def test_a_name_is_read_as_kaggle_writes_it(site: Kaggle, root: Path) -> None:
    name = "Shepherd\u2019s Purse/é.csv"
    site.versions[1] = turned(zipped({name: CSV}), 0x800)
    assert list(held(brought(root)[0])) == [name]


@pytest.mark.parametrize("deep", [False, True], ids=["the archive", "a zip in it"])
def test_what_holds_more_than_the_disk_is_not_unpacked_but_kept(
    site: Kaggle, root: Path, deep: bool
) -> None:
    bomb = {"bomb.csv": bytes(5_000_000)}
    site.holds({"bomb.zip": zipped(bomb)} if deep else bomb)
    site.names = [("bomb.csv", 1)]
    site.free = 5_000_000 + 10**9 - 1
    assert refused(root) == (
        f"churn cannot be kept in {root}/datasets/ann/v1/churn: unpacked it needs 5.0 MB and "
        "1.0 GB for the run itself, and 1.0 GB is free on the disk"
    )
    assert list(held(root)) == [PART]
    site.free += 1
    assert [*held(brought(root)[0]).values()] == [*bomb.values()]
    assert len(site.downloads()) == 1


@pytest.mark.parametrize(
    ("archive", "why"),
    [
        (b"<html>not today</html>", "File is not a zip file"),
        (
            zipped({"a\x1b[2J.csv": CSV}, zipfile.ZIP_STORED).replace(b"12,yes", b"13,yes", 1),
            "Bad CRC-32 for file 'a\\x1b[2J.csv'",
        ),
        (
            # The first byte of what is packed comes behind 30 of the head and 9 of the name.
            (whole := zipped({"churn.csv": CSV}))[:39] + b"\0" + whole[40:],
            "Error -3 while decompressing data",
        ),
        (turned(zipped({"churn.csv": CSV}), 1), "no photos, only 1 with a password"),
        (zipped({"é.csv": CSV}).replace("é".encode(), b"\xff\xfe"), "can't decode byte 0xff"),
        (zipped({"more.zip": zipped({"a.md": b"x"})}), "no table and no photos, only 1 .md"),
    ],
    ids=["a page", "a wrong sum", "garbled", "a password", "a name", "no table"],
)
def test_an_archive_that_is_no_good_is_thrown_away_and_the_line_says_why(
    site: Kaggle, root: Path, archive: bytes, why: str
) -> None:
    site.names, site.versions[1] = [("churn.csv", 9)], archive
    line = refused(root)
    assert line.startswith("the archive of churn cannot be used: ")
    assert why in line
    assert line.endswith(
        ". Download it from https://www.kaggle.com/datasets/ann/churn, look into it and pass the "
        "file you need"
    )
    assert held(root) == {PART: b""}


def test_a_stop_while_it_is_unpacked_leaves_no_half_folder_and_no_download_to_do(
    site: Kaggle, root: Path, halfway: list[Callable[[], None]]
) -> None:
    site.holds({"a.csv": CSV, "b.csv": CSV})
    halfway.append(stop)
    with pytest.raises(KeyboardInterrupt):
        brought(root)
    assert list(held(root)) == [PART]
    assert held(brought(root)[0]) == {"a.csv": CSV, "b.csv": CSV}
    assert site.downloads() == ["bytes=0-"]


def test_what_a_killed_run_left_half_unpacked_is_cleared_away_before_it_asks_for_room(
    site: Kaggle, root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A half folder can be what fills the disk. One of a run that lives, or of another machine,
    whose runs nobody here can see, is left alone."""
    site.holds({"churn.csv": CSV}, version=2)
    here, gone, usage = platform.node(), _ended(), shutil.disk_usage
    # A number is given out again, and a newer version can be out by now.
    killed = [f"v2/.churn.{here}.{gone}", f"v2/.churn.{here}.{os.getpid()}"]
    killed.append(f"v1/.churn.{here}.{gone}")
    others = [f"{here}.1", f"other.local.{gone}", f"{here}.old"]
    others = [f"v2/.churn.{end}" for end in others]
    halves = {end: root / "datasets/ann" / end for end in (*killed, *others)}
    for half in halves.values():
        half.mkdir(parents=True)
        (half / "a.csv").write_bytes(b"half")

    def room(path: Path) -> Any:
        full = any((halves[end] / "a.csv").exists() for end in killed)
        return usage(path)._replace(free=0 if full else 10**12)

    monkeypatch.setattr(shutil, "disk_usage", room)
    assert held(brought(root)[0]) == {"churn.csv": CSV}
    assert [end for end, half in halves.items() if half.exists()] == others
    # One that was killed while this run waited for it goes with the next run.
    (halves[killed[0]]).mkdir()
    brought(root)
    assert [end for end, half in halves.items() if half.exists()] == others
    # One that cannot be deleted is no reason to stop.
    monkeypatch.setattr(os, "rmdir", _denied)
    halves[killed[0]].mkdir()
    assert "here from an earlier run" in brought(root)[1][0]


def test_a_disk_that_lets_nobody_set_a_time_loses_the_source_alone(
    site: Kaggle, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setattr(os, "utime", _denied)
    home = fetch(look(CHURN), say=lambda line: None)
    assert (held(home), source_of(home / "churn.csv")) == ({"churn.csv": CSV}, "")


def test_an_error_without_words_is_told_by_its_name(
    site: Kaggle, root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def ends(*_: Any) -> None:
        raise EOFError

    monkeypatch.setattr(zipfile.ZipFile, "extract", ends)
    assert "the archive of churn cannot be used: EOFError. Download it from" in refused(root)


# ─── The signed address ──────────────────────────────────────────────────────


@pytest.fixture
def server(site: Kaggle, monkeypatch: pytest.MonkeyPatch) -> Iterator[Kaggle]:
    """The same answers over a real connection to this machine."""
    monkeypatch.setattr(kaggle, "_client", CONNECTS)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            address = f"http://{self.headers['host']}{self.path}"
            asked = httpx.Request(self.command, address, headers=dict(self.headers))
            answer = site.answer(asked)
            self.send_response(answer.status_code)
            for name, value in answer.headers.multi_items():
                self.send_header(name, value)
            self.end_headers()
            if self.command == "GET":
                with contextlib.suppress(httpx.HTTPError):
                    for piece in answer.stream:  # type: ignore[union-attr]
                        self.wfile.write(piece)

        def do_HEAD(self) -> None:
            self.do_GET()

        def log_message(self, *args: Any) -> None:
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as host:
        threading.Thread(target=host.serve_forever, args=(0.01,), daemon=True).start()
        # Two names, so that a cookie of the one is none of the other.
        site.storage = f"http://localhost:{host.server_port}"
        monkeypatch.setattr(kaggle, "API", f"http://127.0.0.1:{host.server_port}/api/v1")
        yield site
        host.shutdown()


def test_the_storage_host_gets_no_header_of_ours_but_the_range(server: Kaggle, root: Path) -> None:
    brought(root)
    stored = [one for one in server.asked if one.url.host == "localhost"]
    assert [one.method for one in stored] == ["HEAD", "GET"]
    usual = {"host", "accept", "accept-encoding", "connection", "user-agent"}
    assert {name for one in stored for name in one.headers} - usual == {"range"}
    assert stored[0].headers["user-agent"].startswith("python-httpx/")


def test_the_signed_address_is_in_no_log_no_line_and_no_file(
    server: Kaggle, root: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    server.between = cut
    shown = [refused(root)]
    assert "(RemoteProtocolError). The same command goes on from there" in shown[0]
    assert not any(b"X-Goog" in content for content in held(root).values())
    server.between = lambda: None
    home, said = brought(root)
    assert held(home) == {"churn.csv": CSV}
    assert server.downloads() == ["bytes=0-", f"bytes={len(server.versions[1]) // 2}-"]
    for status in (400, 503):
        server.instead["archive.zip"] = httpx.Response(status)
        with pytest.raises(KaggleError) as why:
            brought(root / "other")
        shown += traceback.format_exception(why.value)
    assert "X-Goog" not in "".join([*shown, *said, caplog.text])
    httpx.get(f"{kaggle.API}/datasets/view/ann/churn")
    assert "HTTP Request: GET" in caplog.text


def test_the_folder_to_work_in_is_the_one_of_the_dataset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    version = tmp_path / "cache/iterate/kaggle/datasets/ann/v1"
    assert kaggle.unpacked_in(version / "photos.1/churn") == version / "churn"
    assert kaggle.unpacked_in(version / "churn") == version / "churn"
    # A folder of one's own can have such a name above it.
    assert kaggle.unpacked_in(tmp_path / "photos.1/pets") == tmp_path / "photos.1/pets"
    # Where a photo lies in the other one is not its path on Kaggle.
    (version / "photos.1/churn/cat").mkdir(parents=True)
    address = f"{kaggle.SITE}/datasets/ann/churn/versions/1"
    assert source_of(version / "photos.1/churn/cat") == address
