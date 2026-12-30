"""The image run's saved network on the host: one staged file per session, and the run
folder keeps only the best experiment's. While a line typed at the terminal can still move
the best, the networks of the other tries wait beside it, and go when the run ends. No
torch here; `iterate.vision` opens the file.
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
import math
import os
import shutil
import stat
import threading
from typing import IO, TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

log = logging.getLogger(__name__)

BEST_MODEL = "best_model.pt"
# The folder in the run's own where the other tries' networks wait, each under its digest,
# and the file there that the run holds a lock on as long as it lives.
WAITING, _HELD = "networks", ".held"
# What stays free on the disk: a session's fits alone stage up to 1 GB of weights.
FREE_BYTES = 2 * 2**30
# The longest a stop waits for another thread to finish a copy.
_STOP_SECONDS = 10.0
_READ_ONLY = stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH


def settle(staged: Path, best: Path, *, is_best: bool) -> None:
    """Called after every experiment. A new best's network replaces the old one, a new
    best that left none takes the old one away, and any other try's file is dropped."""
    if not is_best:
        staged.unlink(missing_ok=True)
    elif staged.exists():
        _place(staged, best)
    else:
        _remove(best)


class Networks:
    """The networks of one run's tries, each staged at the same place by its session.
    ``typing``: a typed line can still make any scored try the best, so the network of each
    waits until ``close``. Else only the best's is kept, as ``settle`` does it.

    A stop may close from another thread, or from a signal in the middle of any step."""

    def __init__(self, staged: Path, *, typing: bool) -> None:
        self._staged, self._typing = staged, typing
        self._lock = threading.RLock()
        self._closed = self._hangs = False
        self._folder: Path | None = None
        self._held: IO[bytes] | None = None
        # The score of each network that is there, by its digest, the higher the better, and
        # the digest of the one that stands at best_model.pt.
        self._scores: dict[str, float] = {}
        self._at_best = ""
        # Those that could not be kept, and why.
        self.dropped: dict[str, str] = {}

    def settle(self, best: Path, *, is_best: bool, score: float | None = None) -> None:
        """Called after every experiment. ``score``: the higher the better, None for a try that
        can never be the best."""
        with self._lock:
            if self._closed:
                return
            if not self._typing:
                settle(self._staged, best, is_best=is_best)
                return
            digest = ""
            if self._staged.exists() and (is_best or score is not None):
                digest = self._wait(best, -math.inf if score is None else score, must=is_best)
            self._staged.unlink(missing_ok=True)
            if is_best:
                self.bring_back(best, digest)
            while _free(best.parent) < FREE_BYTES and self._drop_the_lowest():
                pass

    def bring_back(self, best: Path, sha256: str) -> bool:
        """Put the network with this digest at ``best``, where the one that stood there waits
        from now on. "" is for no best and for one that left no network. Whether it is there. A
        TimeoutError where another thread copies for too long to put it there."""
        self._hangs = not self._lock.acquire(timeout=_STOP_SECONDS)
        if self._hangs and sha256 in ("", self._at_best):
            return bool(sha256)
        if self._hangs:
            raise TimeoutError("another one is still being copied, so what is there is not its own")
        try:
            if self._closed:
                return False
            if sha256 and sha256 == self._at_best:
                return True
            if self._at_best and best.exists():
                os.replace(best, self._beside(best) / f"{self._at_best}.pt")
            self._at_best = ""
            if sha256 not in self._scores:
                return False
            os.replace(self._beside(best) / f"{sha256}.pt", best)
            self._at_best = sha256
            return True
        finally:
            self._lock.release()

    def close(self) -> None:
        """The run is over: what waits goes, the staged file too, and nothing is settled any
        more. The best's network stays."""
        # A stop has waited for that copy already.
        got = self._lock.acquire(timeout=0 if self._hangs else _STOP_SECONDS)
        try:
            self._closed = True
            self._scores.clear()
            if self._held is not None:
                self._held.close()
            if self._folder is not None:
                with contextlib.suppress(OSError):
                    _clear(self._folder)
            shutil.rmtree(self._staged.parent, ignore_errors=True)
        finally:
            if got:
                self._lock.release()

    def _wait(self, best: Path, score: float, *, must: bool) -> str:
        """The digest of the staged network, which waits from now on. "" where the disk has no
        room for it. ``must``: it is the new best's, so the others make room."""
        digest = _sha256(self._staged)
        while digest not in self._scores:
            try:
                _place(self._staged, self._beside(best) / f"{digest}.pt")
            except OSError as exc:
                self._not_kept(digest, str(exc))
                if must and self._drop_the_lowest():
                    continue
                if must:
                    raise
                return ""
            self._scores[digest] = score
            self.dropped.pop(digest, None)
        return digest

    def _drop_the_lowest(self) -> bool:
        """Whether a network was waiting that could go."""
        waiting = [digest for digest in self._scores if digest != self._at_best]
        if not waiting or self._folder is None:
            return False
        lowest = min(waiting, key=self._scores.__getitem__)
        del self._scores[lowest]
        _remove(self._folder / f"{lowest}.pt")
        self._not_kept(lowest, f"under {FREE_BYTES // 2**30} GB were free on the disk")
        return True

    def _not_kept(self, digest: str, why: str) -> None:
        if not self.dropped:
            log.warning(
                "the networks of the lowest tries are not kept (%s). Should a line you type make "
                "one of them the best, only its code is left",
                why,
            )
        self.dropped[digest] = why

    def _beside(self, best: Path) -> Path:
        if self._folder is None:
            folder = best.with_name(WAITING)
            folder.mkdir(parents=True, exist_ok=True)
            self._held = _hold(folder / _HELD)
            self._folder = folder
        return self._folder


def sweep(runs: Path) -> list[str]:
    """Clear away the networks that waited in a run which was cut off, by a kill or a closed
    window, before it could do so itself. A line on each. A run that still goes keeps its own."""
    said = []
    for held in sorted(runs.glob(f"*/{WAITING}/{_HELD}")):
        folder = held.parent
        if not _given_up(held):
            continue
        try:
            sizes = [path.stat().st_size for path in folder.iterdir() if path.name != _HELD]
            _clear(folder)
        except OSError as exc:
            said.append(
                f"a run that was cut off left its networks in {folder}, and they could not be "
                f"removed: {exc}"
            )
            continue
        if not sizes:
            continue
        many = f"{len(sizes)} network{'s' * (len(sizes) != 1)} ({sum(sizes) / 2**20:.1f} MB)"
        said.append(f"removed {many} that a run left in {folder} when it was cut off")
    return said


def _hold(path: Path) -> IO[bytes]:
    """The file, open and locked for as long as this process lives, however it ends."""
    handle = path.open("wb")
    with contextlib.suppress(ImportError, OSError):
        import fcntl

        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return handle


def _given_up(held: Path) -> bool:
    """Whether the run that held this file is gone."""
    try:
        import fcntl
    except ImportError:
        # Windows removes no file that a process has open.
        with contextlib.suppress(OSError):
            held.unlink()
        return not held.exists()
    try:
        with held.open("r+b") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    return True


def _clear(folder: Path) -> None:
    # The held file goes last: while it is there, the next run clears what is left.
    for path in sorted(folder.iterdir(), key=lambda path: path.name == _HELD):
        _remove(path)
    folder.rmdir()


def _free(folder: Path) -> float:
    """The free bytes of the disk this folder is on, as many as anybody wants where nobody
    can say."""
    try:
        return shutil.disk_usage(folder).free
    except OSError:
        return math.inf


def deliver(
    kept: Path,
    wanted: Path,
    *,
    sha256: str | None = None,
    before: Callable[[], None] | None = None,
) -> Path | None:
    """The run folder's network, moved to where `--output` asked for it. None when the
    winner left no file: a file already at `wanted` is then some other run's. `sha256` is
    what the winner's recipe.json recorded, and a file it does not match is removed: a
    settle that failed leaves an earlier best's network in the run folder. `before` runs
    once the network is known to be the winner's, before it goes to `wanted`."""
    if not kept.exists():
        return None
    if sha256 is not None and _sha256(kept) != sha256:
        _remove(kept)
        return None
    if before is not None:
        before()
    if not (wanted.exists() and wanted.samefile(kept)):
        _place(kept, wanted)
    return wanted


def _place(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(dst.name + ".part")
    try:
        # A copy, then a rename inside one folder: the staging slot can sit on another
        # volume, and a stop part way must leave the earlier file whole.
        shutil.copyfile(src, part)
        if dst.exists():
            # Windows will not replace a read-only file.
            _chmod(dst, _READ_ONLY | stat.S_IWUSR)
        os.replace(part, dst)
    finally:
        part.unlink(missing_ok=True)
    # Read-only: a re-run notebook cell that writes best_model.pt fails loudly instead
    # of replacing the scored file.
    _chmod(dst, _READ_ONLY)
    _remove(src)


def _remove(path: Path) -> None:
    # Windows will not unlink a read-only file.
    _chmod(path, _READ_ONLY | stat.S_IWUSR)
    path.unlink(missing_ok=True)


def _chmod(path: Path, mode: int) -> None:
    # Some volumes refuse chmod, and the mode is never worth the network.
    with contextlib.suppress(OSError):
        path.chmod(mode)


def _sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


__all__ = ["BEST_MODEL", "WAITING", "Networks", "deliver", "settle", "sweep"]
