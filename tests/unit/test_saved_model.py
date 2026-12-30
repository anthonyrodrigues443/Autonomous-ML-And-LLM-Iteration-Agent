"""The host side of an image run's saved network: which file the run folder keeps after
each experiment, the networks that wait while a typed line can still move the best, and the move
`--output` asks for. No torch; the files are marker bytes."""

from __future__ import annotations

import contextlib
import hashlib
import shutil
import signal
import stat
import subprocess
import sys
import textwrap
import threading
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from iterate.deliver import saved_model
from iterate.deliver.saved_model import BEST_MODEL, WAITING, Networks, deliver, settle, sweep

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.unit


def _slot(tmp_path: Path, data: bytes | None) -> Path:
    staged = tmp_path / "staging" / BEST_MODEL
    staged.parent.mkdir(exist_ok=True)
    if data is not None:
        staged.write_bytes(data)
    return staged


def _writable(path: Path) -> bool:
    return bool(path.stat().st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


def test_a_new_best_moves_its_network_into_the_run_folder(tmp_path: Path) -> None:
    staged, best = _slot(tmp_path, b"first"), tmp_path / "runs" / "r1" / BEST_MODEL
    settle(staged, best, is_best=True)
    assert best.read_bytes() == b"first"
    assert not staged.exists()
    assert not _writable(best)


def test_a_better_try_replaces_a_read_only_best(tmp_path: Path) -> None:
    best = tmp_path / "runs" / "r1" / BEST_MODEL
    settle(_slot(tmp_path, b"first"), best, is_best=True)
    settle(_slot(tmp_path, b"second"), best, is_best=True)
    assert best.read_bytes() == b"second"
    assert not _writable(best)
    assert [p.name for p in best.parent.iterdir()] == [BEST_MODEL]


def test_a_try_that_is_not_the_best_is_dropped_and_the_best_stays(tmp_path: Path) -> None:
    best = tmp_path / "runs" / "r1" / BEST_MODEL
    settle(_slot(tmp_path, b"first"), best, is_best=True)
    staged = _slot(tmp_path, b"a loser")
    settle(staged, best, is_best=False)
    assert best.read_bytes() == b"first"
    assert not staged.exists()


def test_a_new_best_that_left_no_network_takes_the_old_one_away(tmp_path: Path) -> None:
    """An own-model winner: the old file is another try's, and best.json names this one."""
    best = tmp_path / "runs" / "r1" / BEST_MODEL
    settle(_slot(tmp_path, b"first"), best, is_best=True)
    settle(_slot(tmp_path, None), best, is_best=True)
    assert not best.exists()


def test_nothing_staged_and_nothing_kept_is_not_an_error(tmp_path: Path) -> None:
    best = tmp_path / "runs" / "r1" / BEST_MODEL
    settle(_slot(tmp_path, None), best, is_best=False)
    settle(_slot(tmp_path, None), best, is_best=True)
    assert not best.parent.exists()


def test_a_copy_that_stops_part_way_leaves_the_earlier_best_whole(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    best = tmp_path / "runs" / "r1" / BEST_MODEL
    settle(_slot(tmp_path, b"first"), best, is_best=True)
    staged = _slot(tmp_path, b"second")

    def stopped(src: Path, dst: Path) -> None:
        dst.write_bytes(b"sec")
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(shutil, "copyfile", stopped)
    with pytest.raises(OSError, match="No space"):
        settle(staged, best, is_best=True)
    assert best.read_bytes() == b"first"
    assert [p.name for p in best.parent.iterdir()] == [BEST_MODEL]


def test_output_moves_the_network_and_keeps_it_read_only(tmp_path: Path) -> None:
    kept = tmp_path / "runs" / "r1" / BEST_MODEL
    settle(_slot(tmp_path, b"winner"), kept, is_best=True)
    wanted = tmp_path / "models" / "flowers.pt"
    assert deliver(kept, wanted) == wanted
    assert wanted.read_bytes() == b"winner"
    assert not _writable(wanted)
    assert not kept.exists()


def test_the_default_output_is_the_file_where_it_already_is(tmp_path: Path) -> None:
    kept = tmp_path / "runs" / "r1" / BEST_MODEL
    settle(_slot(tmp_path, b"winner"), kept, is_best=True)
    assert deliver(kept, kept) == kept
    assert deliver(kept, kept.parent / "." / BEST_MODEL) == kept.parent / "." / BEST_MODEL
    assert kept.read_bytes() == b"winner"


def test_a_winner_with_no_network_never_claims_a_file_already_at_output(tmp_path: Path) -> None:
    wanted = tmp_path / "models" / "flowers.pt"
    wanted.parent.mkdir()
    wanted.write_bytes(b"an earlier run's")
    assert deliver(tmp_path / "runs" / "r1" / BEST_MODEL, wanted) is None
    assert wanted.read_bytes() == b"an earlier run's"


def test_a_network_the_winners_recipe_vouches_for_is_delivered(tmp_path: Path) -> None:
    kept = tmp_path / "runs" / "r1" / BEST_MODEL
    settle(_slot(tmp_path, b"winner"), kept, is_best=True)
    assert deliver(kept, kept, sha256=hashlib.sha256(b"winner").hexdigest()) == kept
    assert kept.read_bytes() == b"winner"


def test_what_must_go_first_runs_once_the_network_is_vouched_for_and_before_it_lands(
    tmp_path: Path,
) -> None:
    """The run takes an earlier run's int8 copy away there, so the copy never sits beside
    the new network. A network that is not the winner's, or none, moves nothing, so
    nothing goes first."""
    kept = tmp_path / "runs" / "r1" / BEST_MODEL
    settle(_slot(tmp_path, b"winner"), kept, is_best=True)
    wanted = tmp_path / "models" / "flowers.pt"
    wanted.parent.mkdir()
    wanted.write_bytes(b"an earlier run's")
    seen: list[bytes] = []

    def first() -> None:
        seen.append(wanted.read_bytes())

    winner = hashlib.sha256(b"winner").hexdigest()
    assert deliver(kept, wanted, sha256="not the winner's", before=first) is None
    assert deliver(tmp_path / "runs" / "r2" / BEST_MODEL, wanted, before=first) is None
    assert seen == []
    settle(_slot(tmp_path, b"winner"), kept, is_best=True)
    assert deliver(kept, wanted, sha256=winner, before=first) == wanted
    assert seen == [b"an earlier run's"]
    assert wanted.read_bytes() == b"winner"


@pytest.mark.parametrize("recorded", [hashlib.sha256(b"the winner").hexdigest(), ""])
def test_another_trys_network_is_never_delivered_as_the_winners(
    tmp_path: Path, recorded: str
) -> None:
    """A settle that failed leaves the earlier best in the run folder. `""` is a winner
    whose recipe.json names no network at all."""
    kept = tmp_path / "runs" / "r1" / BEST_MODEL
    settle(_slot(tmp_path, b"an earlier best"), kept, is_best=True)
    wanted = tmp_path / "models" / "flowers.pt"
    assert deliver(kept, wanted, sha256=recorded) is None
    assert not kept.exists()
    assert not wanted.exists()


def test_a_volume_that_refuses_chmod_still_delivers_the_latest_best(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refused(self: Path, mode: int, *, follow_symlinks: bool = True) -> None:
        raise PermissionError(1, "Operation not permitted", str(self))

    monkeypatch.setattr(type(tmp_path), "chmod", refused)
    kept = tmp_path / "runs" / "r1" / BEST_MODEL
    settle(_slot(tmp_path, b"first"), kept, is_best=True)
    staged = _slot(tmp_path, b"second")
    settle(staged, kept, is_best=True)
    assert not staged.exists()
    wanted = tmp_path / "models" / "flowers.pt"
    assert deliver(kept, wanted, sha256=hashlib.sha256(b"second").hexdigest()) == wanted
    assert wanted.read_bytes() == b"second"
    assert not kept.exists()


def test_a_read_only_network_is_removed_where_unlink_refuses_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Windows: unlink fails on a file with no write bit."""
    unlink = type(tmp_path).unlink

    def windows_unlink(self: Path, missing_ok: bool = False) -> None:
        if self.exists() and not _writable(self):
            raise PermissionError(13, "Access is denied", str(self))
        unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(type(tmp_path), "unlink", windows_unlink)
    kept = tmp_path / "runs" / "r1" / BEST_MODEL
    settle(_slot(tmp_path, b"first"), kept, is_best=True)
    settle(_slot(tmp_path, b"second"), kept, is_best=True)
    wanted = tmp_path / "models" / "flowers.pt"
    assert deliver(kept, wanted) == wanted
    assert wanted.read_bytes() == b"second"
    assert not kept.exists()

    settle(_slot(tmp_path, b"third"), kept, is_best=True)
    assert deliver(kept, kept, sha256="not the winner's") is None
    assert not kept.exists()

    settle(_slot(tmp_path, b"fourth"), kept, is_best=True)
    settle(_slot(tmp_path, None), kept, is_best=True)
    assert not kept.exists()


# ─── while a typed line can still move the best ──────────────────────────────


@pytest.fixture(autouse=True)
def _room_on_the_disk(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shutil, "disk_usage", lambda path: SimpleNamespace(free=2**40))


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class _Run:
    """A run's folder and its networks. Each try leaves marker bytes for its network."""

    def __init__(self, root: Path, *, typing: bool = True, name: str = "r1") -> None:
        self.staged = root / f"staging-{name}" / BEST_MODEL
        self.staged.parent.mkdir()
        self.best = root / "runs" / name / BEST_MODEL
        self.networks = Networks(self.staged, typing=typing)

    def tries(self, data: bytes | None, score: float | None = 0.5, *, wins: bool = False) -> None:
        if data is not None:
            self.staged.write_bytes(data)
        self.networks.settle(self.best, is_best=wins, score=score)
        assert not self.staged.exists()

    def moves_to(self, data: bytes | None) -> bool:
        return self.networks.bring_back(self.best, _digest(data) if data else "")

    @property
    def now(self) -> bytes | None:
        """The network that the run would deliver."""
        return self.best.read_bytes() if self.best.exists() else None

    @property
    def waiting(self) -> set[bytes]:
        folder = self.best.with_name(WAITING)
        return {path.read_bytes() for path in folder.glob("*.pt")}


def test_every_scored_try_waits_and_the_right_one_comes_back(tmp_path: Path) -> None:
    run = _Run(tmp_path)
    run.tries(b"first", 0.90, wins=True)
    run.tries(b"second", 0.85)
    run.tries(b"third", 0.95, wins=True)
    assert (run.now, run.waiting) == (b"third", {b"first", b"second"})
    assert not _writable(run.best)

    # A bar throws the third out, then the first as well, then every bar is dropped.
    assert run.moves_to(b"first")
    assert (run.now, run.waiting) == (b"first", {b"second", b"third"})
    assert run.moves_to(b"second")
    assert run.moves_to(b"third")
    assert (run.now, run.waiting) == (b"third", {b"first", b"second"})

    run.networks.close()
    assert [path.name for path in run.best.parent.iterdir()] == [BEST_MODEL]
    assert run.now == b"third"
    assert not run.staged.parent.exists()


def test_with_no_best_there_is_no_file_and_an_undo_brings_it_back(tmp_path: Path) -> None:
    run = _Run(tmp_path)
    run.tries(b"first", wins=True)
    assert not run.moves_to(None)
    assert (run.now, run.waiting) == (None, {b"first"})
    assert run.moves_to(b"first")
    assert (run.now, run.waiting) == (b"first", set())
    assert not run.moves_to(None)
    run.networks.close()
    assert list(run.best.parent.iterdir()) == []


def test_the_next_best_steps_in_where_there_was_none(tmp_path: Path) -> None:
    """An own network leaves no file: the best has none then, and the ones before it still wait."""
    run = _Run(tmp_path)
    run.tries(b"first", 0.5, wins=True)
    run.tries(None, 0.6, wins=True)
    assert (run.now, run.waiting) == (None, {b"first"})
    run.tries(b"third", 0.7, wins=True)
    assert (run.now, run.waiting) == (b"third", {b"first"})
    assert run.moves_to(b"first")


def test_two_tries_with_the_same_network_are_one_file(tmp_path: Path) -> None:
    """Which stays as long as one of them can be the best."""
    run = _Run(tmp_path)
    run.tries(b"same", 0.9, wins=True)
    run.tries(b"same", 0.9)
    assert (run.now, run.waiting) == (b"same", set())
    run.tries(b"other", 0.95, wins=True)
    run.tries(b"same", 0.9)
    assert (run.now, run.waiting) == (b"other", {b"same"})
    assert run.moves_to(b"same")
    assert run.moves_to(b"same")
    assert (run.now, run.waiting) == (b"same", {b"other"})


def test_a_try_that_can_never_win_leaves_nothing(tmp_path: Path) -> None:
    """One with a leak, over the serving budget or without a score."""
    run = _Run(tmp_path)
    run.tries(b"a leak", None)
    assert not run.best.parent.exists()
    run.tries(b"first", wins=True)
    run.tries(b"too dear", None)
    assert (run.now, run.waiting) == (b"first", set())


def test_in_a_script_nothing_waits(tmp_path: Path) -> None:
    run = _Run(tmp_path, typing=False)
    run.tries(b"first", wins=True)
    run.tries(b"second")
    run.tries(b"third", wins=True)
    assert run.now == b"third"
    assert [path.name for path in run.best.parent.iterdir()] == [BEST_MODEL]
    run.networks.close()
    assert run.now == b"third"
    assert not run.staged.parent.exists()


def _disk(monkeypatch: pytest.MonkeyPatch, run: _Run, networks: int) -> None:
    """A disk that holds so many networks of this run beside what has to stay free."""

    def usage(path: Any) -> Any:
        used = len(run.waiting) + (run.now is not None)
        return SimpleNamespace(free=saved_model.FREE_BYTES + networks - used)

    monkeypatch.setattr(shutil, "disk_usage", usage)


def test_no_more_networks_wait_than_the_disk_can_carry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The one of the lowest try goes first, and never the best's."""
    run = _Run(tmp_path)
    _disk(monkeypatch, run, 3)
    for n, (score, wins) in enumerate([(0.7, True), (0.9, True), (0.8, False), (0.6, False)]):
        run.tries(b"%d" % n, score, wins=wins)
    assert (run.now, run.waiting) == (b"1", {b"0", b"2"})
    run.tries(b"4", 0.95, wins=True)
    assert (run.now, run.waiting) == (b"4", {b"1", b"2"})

    why = "under 2 GB were free on the disk"
    assert run.networks.dropped == {_digest(b"3"): why, _digest(b"0"): why}
    assert not run.moves_to(b"0")
    assert (run.now, run.waiting) == (None, {b"4", b"1", b"2"})
    assert run.moves_to(b"2")
    said = [record.getMessage() for record in caplog.records]
    assert said == [
        f"the networks of the lowest tries are not kept ({why}). Should a line you type make one of"
        " them the best, only its code is left"
    ]


def test_a_disk_that_is_full_for_good_keeps_the_best_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _Run(tmp_path)
    _disk(monkeypatch, run, -5)
    run.tries(b"first", 0.5, wins=True)
    run.tries(b"second", 0.4)
    run.tries(b"third", 0.6, wins=True)
    assert (run.now, run.waiting) == (b"third", set())


def test_a_copy_the_full_disk_stops_costs_no_try_and_the_best_goes_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run, room = _Run(tmp_path), [2]
    real = shutil.copyfile

    def copy(src: Path, dst: Path) -> None:
        if len(run.waiting) + (run.now is not None) >= room[0]:
            dst.write_bytes(b"ha")
            raise OSError(28, "No space left on device")
        real(src, dst)

    monkeypatch.setattr(shutil, "copyfile", copy)
    run.tries(b"first", 0.5, wins=True)
    run.tries(b"second", 0.6)
    run.tries(b"third", 0.4)
    assert (run.now, run.waiting) == (b"first", {b"second"})
    # The new best takes the place of the one that waits.
    run.tries(b"fourth", 0.9, wins=True)
    assert (run.now, run.waiting) == (b"fourth", {b"first"})
    room[0] = 0
    with pytest.raises(OSError, match="No space"):
        run.tries(b"fifth", 0.95, wins=True)
    assert (run.now, run.waiting) == (b"fourth", set())
    assert run.networks.dropped[_digest(b"fifth")] == "[Errno 28] No space left on device"


def test_a_ctrl_c_in_the_middle_of_a_copy_leaves_the_best_in_its_place(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _Run(tmp_path)
    run.tries(b"first", wins=True)

    def pressed(src: Path, dst: Path) -> None:
        dst.write_bytes(b"sec")
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(shutil, "copyfile", pressed)
        run.staged.write_bytes(b"second")
        with pytest.raises(KeyboardInterrupt):
            run.networks.settle(run.best, is_best=True, score=0.9)
    assert (run.now, run.waiting) == (b"first", set())
    run.networks.close()
    assert [path.name for path in run.best.parent.iterdir()] == [BEST_MODEL]


@pytest.mark.parametrize("ends", [True, False], ids=["a copy that ends", "one that hangs"])
def test_a_typed_stop_waits_for_the_copy_that_goes_and_not_for_good(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ends: bool
) -> None:
    """A line is read on another thread than the run's own."""
    run, real = _Run(tmp_path), shutil.copyfile
    run.tries(b"first", wins=True)
    copying, go_on, done = threading.Event(), threading.Event(), threading.Event()

    def copy(src: Path, dst: Path) -> None:
        copying.set()
        go_on.wait(20)
        real(src, dst)

    def step() -> None:
        run.staged.write_bytes(b"second")
        with contextlib.suppress(OSError):
            run.networks.settle(run.best, is_best=True, score=0.9)
        done.set()

    monkeypatch.setattr(shutil, "copyfile", copy)
    monkeypatch.setattr(saved_model, "_STOP_SECONDS", 10.0 if ends else 0.1)
    threading.Thread(target=step, daemon=True).start()
    assert copying.wait(10)
    if ends:
        threading.Timer(0.1, go_on.set).start()
    run.networks.close()
    assert run.now == (b"second" if ends else b"first")
    if ends:
        assert [path.name for path in run.best.parent.iterdir()] == [BEST_MODEL]
    go_on.set()
    assert done.wait(10)


def test_a_stop_from_the_middle_of_a_step_closes_and_nothing_is_settled_behind_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A second Ctrl-C runs its handler on the thread that is in the step already."""
    run, real = _Run(tmp_path), shutil.copyfile
    run.tries(b"first", wins=True)

    def pressed(src: Path, dst: Path) -> None:
        real(src, dst)
        run.networks.close()

    monkeypatch.setattr(shutil, "copyfile", pressed)
    done = threading.Event()

    def step() -> None:
        run.staged.write_bytes(b"second")
        with contextlib.suppress(OSError):
            run.networks.settle(run.best, is_best=True, score=0.9)
        done.set()

    threading.Thread(target=step, daemon=True).start()
    assert done.wait(10)
    assert run.now in (b"first", b"second")
    assert [path.name for path in run.best.parent.iterdir()] == [BEST_MODEL]
    run.staged.parent.mkdir()
    run.staged.write_bytes(b"third")
    run.networks.settle(run.best, is_best=True, score=1.0)
    assert run.now in (b"first", b"second")


# A run that keeps two networks and is cut off: it says so, then waits to be killed.
_CUT_OFF = """
import sys
from pathlib import Path
from iterate.deliver.saved_model import BEST_MODEL, Networks
root = Path(sys.argv[1])
staged = root / "staging" / BEST_MODEL
staged.parent.mkdir()
networks = Networks(staged, typing=True)
for data, wins in ((b"first", True), (b"second", False), (b"third", False)):
    staged.write_bytes(data * 1000)
    networks.settle(root / "runs" / "cut" / BEST_MODEL, is_best=wins, score=0.5)
print("kept", flush=True)
sys.stdin.read()
"""


@pytest.mark.skipif(not hasattr(signal, "SIGKILL"), reason="POSIX signals")
def test_the_next_run_clears_what_a_run_left_that_was_cut_off(tmp_path: Path) -> None:
    """A kill gives a run no moment to clear up. While it still goes, nobody touches it."""
    script = textwrap.dedent(_CUT_OFF)
    run = subprocess.Popen(
        [sys.executable, "-c", script, str(tmp_path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    assert run.stdout is not None
    assert run.stdout.readline() == "kept\n"
    cut = tmp_path / "runs" / "cut"
    assert len(list((cut / WAITING).glob("*.pt"))) == 2
    assert sweep(tmp_path / "runs") == []
    assert len(list((cut / WAITING).glob("*.pt"))) == 2

    run.kill()
    run.communicate()
    assert sweep(tmp_path / "runs") == [
        f"removed 2 networks (0.0 MB) that a run left in {cut / WAITING} when it was cut off"
    ]
    assert [path.name for path in cut.iterdir()] == [BEST_MODEL]
    assert sweep(tmp_path / "runs") == []


def test_a_run_cut_off_with_no_network_waiting_is_cleared_without_a_word(tmp_path: Path) -> None:
    run = _Run(tmp_path)
    run.tries(b"first", 0.5, wins=True)
    assert run.networks._held is not None
    run.networks._held.close()
    assert run.best.with_name(WAITING).exists()
    assert sweep(tmp_path / "runs") == []
    assert not run.best.with_name(WAITING).exists()


def test_what_cannot_be_cleared_is_named(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run = _Run(tmp_path)
    run.tries(b"first", 0.5)
    assert run.networks._held is not None
    run.networks._held.close()

    def refused(path: Path) -> None:
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(saved_model, "_remove", refused)
    assert sweep(tmp_path / "runs") == [
        f"a run that was cut off left its networks in {run.best.with_name(WAITING)}, and they could"
        " not be removed: [Errno 1] Operation not permitted"
    ]


def test_what_the_end_could_not_clear_the_next_run_does(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run, real = _Run(tmp_path), saved_model._remove
    run.tries(b"first", 0.5)
    run.tries(b"second", 0.4)

    def refused(path: Path) -> None:
        if path.suffix == ".pt":
            raise PermissionError(1, "Operation not permitted")
        real(path)

    with monkeypatch.context() as patch:
        patch.setattr(saved_model, "_remove", refused)
        run.networks.close()
    assert run.waiting == {b"first", b"second"}
    (line,) = sweep(tmp_path / "runs")
    assert line.startswith("removed 2 networks (")
    assert not run.best.with_name(WAITING).exists()


def test_a_folder_of_that_name_that_is_no_runs_stays(tmp_path: Path) -> None:
    theirs = tmp_path / "runs" / "r1" / WAITING
    theirs.mkdir(parents=True)
    (theirs / "mine.pt").write_bytes(b"theirs")
    assert sweep(tmp_path / "runs") == []
    assert (theirs / "mine.pt").exists()
    assert sweep(tmp_path / "nothing here") == []


def test_the_host_side_loads_no_torch() -> None:
    script = (
        "import sys; import iterate.deliver.saved_model; "
        "print('torch' in sys.modules, 'numpy' in sys.modules)"
    )
    out = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True, timeout=60
    )
    assert out.stdout.split() == ["False", "False"]
    assert saved_model.__all__ == [
        "BEST_MODEL",
        "WAITING",
        "Networks",
        "deliver",
        "settle",
        "sweep",
    ]


def test_a_stop_waits_for_a_copy_that_hangs_only_so_long(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    monkeypatch.setattr(saved_model, "_STOP_SECONDS", 0.05)
    networks = saved_model.Networks(tmp_path / "staged" / "net.pt", typing=True)
    copies, over = threading.Event(), threading.Event()

    def hangs() -> None:
        with networks._lock:
            copies.set()
            over.wait(20)

    other = threading.Thread(target=hangs)
    other.start()
    assert copies.wait(20)
    assert networks.bring_back(tmp_path / "best_model.pt", "") is False
    over.set()
    other.join()


@pytest.mark.parametrize("moved", [True, False], ids=["the best has moved", "it stands there"])
def test_a_stop_that_waited_for_a_copy_in_vain_waits_once_and_names_what_is_there(
    moved: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading
    import time

    monkeypatch.setattr(saved_model, "_STOP_SECONDS", 0.2)
    run = _Run(tmp_path)
    run.tries(b"one", wins=True)
    run.tries(b"two", wins=True)
    copies, over = threading.Event(), threading.Event()

    def hangs() -> None:
        with run.networks._lock:
            copies.set()
            over.wait(20)

    other = threading.Thread(target=hangs)
    other.start()
    assert copies.wait(20)
    began = time.monotonic()
    if moved:
        with pytest.raises(TimeoutError, match="another one is still being copied"):
            run.moves_to(b"one")
    else:
        assert run.moves_to(b"two")
    run.networks.close()
    assert time.monotonic() - began < 0.38
    assert run.now == b"two"
    over.set()
    other.join()
