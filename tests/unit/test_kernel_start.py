"""How a local kernel starts, restarts and fails to start.

Real kernels, offline: what the process writes stays off the terminal, a start that
fails says why and leaves nothing behind, and a restart needs nothing the old process
may still hold and opens nothing a process it left behind can reach.
"""

from __future__ import annotations

import asyncio
import json
import os
import signal
import socket
import tempfile
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import pytest
import zmq
from jupyter_client.blocking import BlockingKernelClient
from jupyter_client.channels import HBChannel
from jupyter_client.connect import LocalPortCache
from jupyter_client.provisioning import local_provisioner

from iterate.adapters.compute import confine
from iterate.adapters.compute import kernel as compute_kernel
from iterate.adapters.compute.kernel import KEY_HIDDEN, LocalKernel

if TYPE_CHECKING:
    import subprocess
    from collections.abc import Callable, Iterator

pytestmark = pytest.mark.unit

sandboxed = pytest.mark.skipif(
    not confine.sandbox_available(), reason="needs macOS sandbox-exec outside another sandbox"
)


class _Launch(NamedTuple):
    """One kernel process, with the three folders its kernel made for it."""

    process: subprocess.Popen[bytes]
    workdir: Path
    scratch: Path
    starts: Path

    def left(self) -> list[Path]:
        return [folder for folder in (self.workdir, self.scratch, self.starts) if folder.exists()]


@pytest.fixture
def launches(monkeypatch: pytest.MonkeyPatch) -> list[_Launch]:
    seen: list[_Launch] = []
    real = local_provisioner.launch_kernel

    def launch(cmd: list[str], **kwargs: Any) -> subprocess.Popen[bytes]:
        process = real(cmd, **kwargs)
        workdir, scratch = Path(kwargs["cwd"]), Path(kwargs["env"]["TMPDIR"])
        seen.append(_Launch(process, workdir, scratch, Path(cmd[-1]).parents[1]))
        return process

    monkeypatch.setattr(local_provisioner, "launch_kernel", launch)
    return seen


@pytest.fixture
def boot() -> Iterator[Callable[..., LocalKernel]]:
    started: list[LocalKernel] = []

    def _boot(**kwargs: Any) -> LocalKernel:
        kernel = LocalKernel(**kwargs)
        started.append(kernel)
        kernel.start({"data.txt": b"hello"})
        return kernel

    yield _boot
    for kernel in started:
        kernel.close()


@pytest.fixture
def taken(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[[int], None]]:
    """``taken(n)``: the next n ports picked for a kernel are one another process holds."""
    left = [0]
    pick = LocalPortCache.find_available_port
    with socket.socket() as holder:
        holder.bind(("127.0.0.1", 0))
        holder.listen()

        def find(self: LocalPortCache, ip: str) -> int:
            if left[0] == 0:
                return pick(self, ip)
            left[0] -= 1
            return int(holder.getsockname()[1])

        def take(picks: int) -> None:
            left[0] = picks

        monkeypatch.setattr(LocalPortCache, "find_available_port", find)
        yield take


@pytest.fixture
def left_behind() -> Iterator[Callable[[LocalKernel, str], None]]:
    """``left_behind(kernel, does)``: a cell starts a process in a session of its own, so
    the kill of the kernel leaves it. It runs ``does`` over and over, with ``made`` the
    folders made for a kernel since."""
    pids: list[int] = []

    def leave(kernel: LocalKernel, does: str) -> None:
        code = (
            "import glob, os, pathlib, time\n"
            "from ipykernel import get_connection_file\n"
            "kernels = str(pathlib.Path(get_connection_file()).parents[1] / 'kernel-*')\n"
            "old = set(glob.glob(kernels))\n"
            "away, tell = os.pipe()\n"
            "child = os.fork()\n"
            "if child == 0:\n"
            "    try:\n"
            "        os.setsid()\n"
            "        os.write(tell, b'x')\n"
            "        end = time.monotonic() + 60\n"
            "        while time.monotonic() < end:\n"
            "            made = set(glob.glob(kernels)) - old\n"
            "            try:\n"
            f"                {does}\n"
            "            except OSError:\n"
            "                pass\n"
            "            time.sleep(0.005)\n"
            "    finally:\n"
            "        os._exit(0)\n"
            "_ = os.read(away, 1)\n"
            "print(child)\n"
        )
        pids.append(int(_said(kernel, code)))

    yield leave
    for pid in pids:
        os.kill(pid, signal.SIGKILL)


def _said(kernel: LocalKernel, code: str) -> str:
    result = kernel.run_cell(code, timeout=60)
    assert result.ok, result.error
    return result.stdout.strip()


def _running(launches: list[_Launch]) -> list[bool]:
    return [launch.process.poll() is None for launch in launches]


def _until(done: Callable[[], bool]) -> None:
    end = time.monotonic() + 30
    while not done():
        assert time.monotonic() < end, "the process a cell left did not get its turn"
        time.sleep(0.005)


def _after_the_wait(monkeypatch: pytest.MonkeyPatch, error: BaseException) -> None:
    """The next kernel answers, and then waiting for it raises ``error``."""
    wait, left = BlockingKernelClient.wait_for_ready, [error]

    def answered(self: BlockingKernelClient, timeout: float | None = None) -> None:
        wait(self, timeout=timeout)
        if left:
            raise left.pop()

    monkeypatch.setattr(BlockingKernelClient, "wait_for_ready", answered)


# ─── what the process writes ───────────────────────────────────────────────


def test_nothing_the_kernel_process_writes_itself_reaches_the_terminal(
    boot: Callable[..., LocalKernel], capfd: pytest.CaptureFixture[str]
) -> None:
    """Under pytest ipykernel leaves a cell's file descriptors alone, so a cell that
    writes to 1 or 2 writes to the process's own stdout or stderr."""
    kernel = boot()
    code = "import os\n_ = os.write(1, b'to stdout'), os.write(2, b'to stderr')"
    _said(kernel, code)
    kernel.restart()
    _said(kernel, code)
    kernel.close()
    assert tuple(capfd.readouterr()) == ("", "")


def test_what_a_cell_prints_still_comes_back_over_the_session(
    boot: Callable[..., LocalKernel],
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("PYTEST_CURRENT_TEST")
    kernel = boot()
    code = (
        "import os, sys, time\n"
        "print('a warning', file=sys.stderr)\n"
        "_ = os.write(1, b'a line of a library'), os.write(2, b'an error of a library')\n"
        "time.sleep(0.5)\n"
    )
    before = kernel.run_cell(code, timeout=60)
    kernel.restart()
    after = kernel.run_cell(code, timeout=60)
    for result in (before, after):
        assert result.ok, result.error
        assert "a line of a library" in result.stdout
        assert "a warning" in result.stderr
        assert "an error of a library" in result.stderr
    assert tuple(capfd.readouterr()) == ("", "")


# ─── a start that fails ────────────────────────────────────────────────────

# What ipykernel 7.4 writes in the middle of every start.
_UNENCRYPTED = (
    "[IPKernelApp] WARNING | Kernel is running over TCP without encryption. All "
    "communication (including code and outputs) is sent in plain text and is susceptible "
    "to eavesdropping."
)
# ipykernel itself, killed once it has bound its ports.
_KILLED = (
    "import os, signal\n"
    "from ipykernel.kernelapp import IPKernelApp\n"
    "IPKernelApp.init_kernel = lambda self: os.kill(os.getpid(), signal.SIGKILL)\n"
    "IPKernelApp.launch_instance()\n"
)


@pytest.mark.parametrize(
    ("launcher", "wait", "says"),
    [
        (
            "import os, sys\n"
            "print('loading', file=sys.stderr)\n"
            "print('\\x1b[31mno server for ' + os.environ['ITERATE_TARGET_API_KEY'] + '\\x1b[0m\\n\\n  ', "
            "file=sys.stderr)\n"
            "sys.exit(3)\n",
            60.0,
            "the kernel did not start: Kernel died before replying to kernel_info. "
            f"Its last line: no server for {KEY_HIDDEN}",
        ),
        (
            "import sys, time\n"
            "print('waiting for a lock', file=sys.stderr, flush=True)\n"
            "time.sleep(60)\n",
            3.0,
            "the kernel did not start: Kernel didn't respond in 3 seconds. "
            "Its last line: waiting for a lock",
        ),
        (
            "raise SystemExit(3)\n",
            60.0,
            "the kernel did not start: Kernel died before replying to kernel_info",
        ),
        (
            "import sys, time\n"
            f"print({_UNENCRYPTED!r}, file=sys.stderr, flush=True)\n"
            "time.sleep(60)\n",
            3.0,
            "the kernel did not start: Kernel didn't respond in 3 seconds",
        ),
        (
            _KILLED,
            60.0,
            "the kernel did not start: Kernel died before replying to kernel_info",
        ),
        (
            "import sys\n"
            "print('no room left on the disk', file=sys.stderr)\n"
            f"print({_UNENCRYPTED!r}, file=sys.stderr)\n"
            "sys.exit(3)\n",
            60.0,
            "the kernel did not start: Kernel died before replying to kernel_info. "
            "Its last line: no room left on the disk",
        ),
    ],
    ids=["dies", "hangs", "dies without a word", "slow", "killed", "dies after a word"],
)
def test_a_start_that_fails_says_the_last_line_and_leaves_nothing_behind(
    launches: list[_Launch],
    monkeypatch: pytest.MonkeyPatch,
    launcher: str,
    wait: float,
    says: str,
) -> None:
    """`python -m` looks in the working folder first, so a file there stands in for the
    kernel's own launcher."""
    monkeypatch.setattr(compute_kernel, "START_SECONDS", wait)
    kernel = LocalKernel(target_key="gsk-the-target-key")
    with pytest.raises(RuntimeError) as failed:
        kernel.start({"ipykernel_launcher.py": launcher.encode()})
    assert str(failed.value) == says
    assert _running(launches) == [False, False]
    assert launches[0].left() == []
    with pytest.raises(RuntimeError, match="kernel not started"):
        kernel.run_cell("1", timeout=1)


def test_a_first_start_that_finds_a_port_taken_tries_once_more(
    boot: Callable[..., LocalKernel], launches: list[_Launch], taken: Callable[[int], None]
) -> None:
    taken(1)
    kernel = boot()
    assert _running(launches) == [False, True]
    assert _said(kernel, "print(open('data.txt').read())") == "hello"


def _ends(start: Callable[[], None]) -> BaseException | None:
    """What a start that may never end raised. A thread, so one that hangs fails its test
    and does not hold up the rest."""
    raised: list[BaseException] = []

    def run() -> None:
        try:
            start()
        except BaseException as exc:
            raised.append(exc)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(30)
    assert not thread.is_alive(), "the start never ended"
    return raised[0] if raised else None


def test_a_start_ends_where_another_program_answers_on_its_port(
    launches: list[_Launch], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The other program is a kernel's output socket, which takes no requests, and the
    kernel's own process is alive and silent."""
    monkeypatch.setattr(compute_kernel, "START_SECONDS", 3.0)
    monkeypatch.setattr(compute_kernel, "SEND_SECONDS", 0.2)
    with zmq.Context() as context, context.socket(zmq.PUB) as other:
        port = other.bind_to_random_port("tcp://127.0.0.1")
        monkeypatch.setattr(LocalPortCache, "find_available_port", lambda *_: port)
        silent = {"ipykernel_launcher.py": b"import time\ntime.sleep(60)\n"}
        failed = _ends(lambda: LocalKernel().start(silent))
    assert isinstance(failed, RuntimeError)
    assert str(failed).startswith("the kernel did not start")
    assert _running(launches) == [False, False]
    assert launches[0].left() == []


@pytest.mark.parametrize("nth", [1, 2, 4])
def test_a_start_stopped_by_hand_as_a_socket_is_made_still_ends(
    launches: list[_Launch], monkeypatch: pytest.MonkeyPatch, nth: int
) -> None:
    add, made = zmq.Context._add_socket, []

    def stopped(self: zmq.Context[Any], socket: Any) -> None:
        made.append(1)
        if len(made) == nth:
            raise KeyboardInterrupt
        add(self, socket)

    monkeypatch.setattr(zmq.Context, "_add_socket", stopped)
    assert isinstance(_ends(lambda: LocalKernel().start({})), KeyboardInterrupt)
    assert _running(launches) == [False]
    assert launches[0].left() == []


def test_a_start_stopped_by_hand_as_the_channels_open_still_ends(
    launches: list[_Launch], monkeypatch: pytest.MonkeyPatch
) -> None:
    """jupyter's heartbeat thread goes on for ever if it is told to stop before it runs."""
    beat, open_channels = HBChannel._create_socket, BlockingKernelClient.start_channels

    def late(self: HBChannel) -> None:
        time.sleep(0.5)
        beat(self)

    def stopped(self: BlockingKernelClient, **which: bool) -> None:
        open_channels(self, **which)
        raise KeyboardInterrupt

    monkeypatch.setattr(HBChannel, "_create_socket", late)
    monkeypatch.setattr(BlockingKernelClient, "start_channels", stopped)
    assert isinstance(_ends(lambda: LocalKernel().start({})), KeyboardInterrupt)
    assert _running(launches) == [False]
    assert launches[0].left() == []


def test_a_start_stopped_by_hand_leaves_nothing_behind(
    launches: list[_Launch], monkeypatch: pytest.MonkeyPatch
) -> None:
    wait = BlockingKernelClient.wait_for_ready

    def stopped(self: BlockingKernelClient, timeout: float | None = None) -> None:
        wait(self, timeout=timeout)
        raise KeyboardInterrupt

    monkeypatch.setattr(BlockingKernelClient, "wait_for_ready", stopped)
    with pytest.raises(KeyboardInterrupt):
        LocalKernel().start({})
    (launch,) = launches
    assert launch.process.poll() is not None
    assert launch.left() == []


def test_a_start_stopped_by_hand_as_it_launches_still_ends_in_the_stop(
    launches: list[_Launch], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The stop comes while jupyter is inside its own start, and ending a kernel whose
    start is half done raises an error of jupyter's own."""
    launch_kernel = local_provisioner.launch_kernel

    def stop() -> None:
        raise KeyboardInterrupt

    def launched(cmd: list[str], **kwargs: Any) -> subprocess.Popen[bytes]:
        process = launch_kernel(cmd, **kwargs)
        asyncio.get_running_loop().call_soon(stop)
        return process

    monkeypatch.setattr(local_provisioner, "launch_kernel", launched)
    with pytest.raises(KeyboardInterrupt):
        LocalKernel().start({})
    (launch,) = launches
    assert launch.process.poll() is not None
    assert launch.left() == []


# ─── a restart ─────────────────────────────────────────────────────────────


def test_a_restart_works_while_the_old_ports_are_still_held(
    boot: Callable[..., LocalKernel], launches: list[_Launch]
) -> None:
    """The kernel's forked child has the kernel's sockets, and a session of its own, so
    the kill of the kernel leaves it."""
    kernel = boot()
    ports, client = list(kernel._km.ports), kernel._kc
    holder = int(
        _said(
            kernel,
            "import os, time\n"
            "away, tell = os.pipe()\n"
            "child = os.fork()\n"
            "if child == 0:\n"
            "    os.setsid()\n"
            "    os.write(tell, b'x')\n"
            "    time.sleep(60)\n"
            "    os._exit(0)\n"
            "_ = os.read(away, 1)\n"
            "print(child)\n",
        )
    )
    try:
        kernel.restart()
        for port in ports:
            with socket.socket() as other, pytest.raises(OSError, match="in use"):
                other.bind(("127.0.0.1", port))
    finally:
        os.kill(holder, signal.SIGKILL)
    assert not client.channels_running
    assert len(launches) == 2
    # The interrupt goes to the new process and its answer comes over the new client.
    stopped = kernel.run_cell("import time; time.sleep(30)", timeout=1.0)
    assert (stopped.timed_out, stopped.restarted) == (True, False)
    assert _said(kernel, "print('answers')") == "answers"


def test_a_restart_that_finds_a_port_taken_tries_once_more(
    boot: Callable[..., LocalKernel], launches: list[_Launch], taken: Callable[[int], None]
) -> None:
    kernel = boot()
    taken(1)
    kernel.restart()
    assert _running(launches) == [False, False, True]
    assert _said(kernel, "print(open('data.txt').read())") == "hello"


def test_a_restart_that_fails_twice_says_why_and_closes_clean(
    boot: Callable[..., LocalKernel], launches: list[_Launch], taken: Callable[[int], None]
) -> None:
    kernel = boot()
    taken(10)
    with pytest.raises(RuntimeError, match=r"Its last line: .*Address already in use"):
        kernel.restart()
    assert _running(launches) == [False, False, False]
    kernel.close()
    assert launches[0].left() == []


def test_a_restart_that_is_slow_is_ended_before_it_is_tried_again(
    boot: Callable[..., LocalKernel], launches: list[_Launch], monkeypatch: pytest.MonkeyPatch
) -> None:
    kernel = boot()
    launch_kernel, before = local_provisioner.launch_kernel, []

    def launched(cmd: list[str], **kwargs: Any) -> subprocess.Popen[bytes]:
        before.append(_running(launches))
        return launch_kernel(cmd, **kwargs)

    monkeypatch.setattr(local_provisioner, "launch_kernel", launched)
    _after_the_wait(monkeypatch, RuntimeError("Kernel didn't respond in 60 seconds"))
    kernel.restart()
    assert before == [[False], [False, False]]
    assert _said(kernel, "print('answers')") == "answers"
    kernel.close()
    assert _running(launches) == [False, False, False]


def test_a_restart_stopped_by_hand_is_not_tried_again_and_closes_clean(
    boot: Callable[..., LocalKernel], launches: list[_Launch], monkeypatch: pytest.MonkeyPatch
) -> None:
    kernel = boot()
    _after_the_wait(monkeypatch, KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        kernel.restart()
    kernel.close()
    assert _running(launches) == [False, False]
    assert launches[0].left() == []


def test_a_restarted_kernel_keeps_its_folder_and_its_environment(
    boot: Callable[..., LocalKernel], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The key is read back reversed: printed as it is, it would come out hidden."""
    monkeypatch.setenv("SET_BY_THE_HOST", "at the start")
    kernel = boot(target_key="gsk-the-target-key", env={"HANDED_TO_IT": "yes"})
    code = (
        "import json, os\n"
        "env = {**os.environ, 'ITERATE_TARGET_API_KEY': os.environ['ITERATE_TARGET_API_KEY'][::-1]}\n"
        "print(json.dumps([os.getcwd(), sorted(os.listdir('.')), env]))\n"
    )
    before = json.loads(_said(kernel, code))
    monkeypatch.setenv("SET_BY_THE_HOST", "since")
    monkeypatch.setenv("NEW_ON_THE_HOST", "yes")
    kernel.restart()
    after = json.loads(_said(kernel, code))
    assert after == before
    assert after[2]["ITERATE_TARGET_API_KEY"] == "gsk-the-target-key"[::-1]
    assert (after[2]["HANDED_TO_IT"], after[2]["SET_BY_THE_HOST"]) == ("yes", "at the start")


def _asks_for(path: Path) -> str:
    return (
        "try:\n"
        f"    print('opened', open({str(path)!r}).read())\n"
        "except PermissionError:\n"
        "    print('refused')\n"
    )


def test_a_kernel_is_started_from_one_file_and_leaves_it_as_it_is(
    boot: Callable[..., LocalKernel], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Nothing of the harness's goes where a cell can write. A sandbox lets the kernel
    write nothing beside its file either, so an ipykernel that wrote there would start on
    Linux and not on a Mac."""
    launch_kernel, handed, beside = local_provisioner.launch_kernel, [], []

    def held(folder: Path) -> list[tuple[str, int]]:
        return [(file.name, file.stat().st_mtime_ns) for file in folder.iterdir()]

    def launched(cmd: list[str], **kwargs: Any) -> subprocess.Popen[bytes]:
        handed.append(held(Path(cmd[-1]).parent))
        beside.append(os.listdir(kwargs["env"]["TMPDIR"]))
        return launch_kernel(cmd, **kwargs)

    monkeypatch.setattr(local_provisioner, "launch_kernel", launched)
    kernel = boot()
    first = held(Path(kernel._km.connection_file).parent)
    kernel.restart()
    second = held(Path(kernel._km.connection_file).parent)
    assert [name for name, _ in first + second] == ["kernel.json", "kernel.json"]
    assert [first, second] == handed
    assert beside[0] == []


@sandboxed
def test_a_cell_puts_nothing_where_the_next_connection_file_goes(
    boot: Callable[..., LocalKernel],
) -> None:
    """A process the cell leaves behind can do no more than the cell, and the harness
    would write that file through a link."""
    code = (
        "import pathlib\n"
        "from ipykernel import get_connection_file\n"
        "for folder in list(pathlib.Path(get_connection_file()).parents)[:2]:\n"
        "    try:\n"
        "        (folder / 'link').symlink_to('/')\n"
        "        print('put there')\n"
        "    except PermissionError:\n"
        "        print('refused')\n"
    )
    assert _said(boot(), code).splitlines() == ["refused", "refused"]


def test_a_restart_writes_through_no_link_a_process_left_behind_puts_in_its_way(
    boot: Callable[..., LocalKernel],
    left_behind: Callable[[LocalKernel, str], None],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """With no sandbox the link does get there, and the harness opens nothing by its name."""
    monkeypatch.setattr(confine, "sandbox_available", lambda: False)
    outside = tmp_path / "outside.txt"
    outside.write_text("not a cell's to write")
    kernel = boot()
    left_behind(
        kernel, f"[os.symlink({str(outside)!r}, folder + '/stderr.txt') for folder in made]"
    )
    mkdtemp = tempfile.mkdtemp

    def linked(suffix: str | None = None, prefix: str | None = None, dir: str | None = None) -> str:
        folder = mkdtemp(suffix, prefix, dir)
        if prefix == "kernel-":
            _until(lambda: os.listdir(folder) == ["stderr.txt"])
        return folder

    monkeypatch.setattr(tempfile, "mkdtemp", linked)
    kernel.restart()
    assert outside.read_text() == "not a cell's to write"
    assert _said(kernel, "print(open('data.txt').read())") == "hello"


@sandboxed
def test_a_process_that_rewrites_the_rules_of_a_sandbox_gains_nothing_from_a_restart(
    boot: Callable[..., LocalKernel],
    launches: list[_Launch],
    left_behind: Callable[[LocalKernel, str], None],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    outside = tmp_path / "outside.txt"
    outside.write_text("not for a cell")
    kernel = boot()
    wide = "(version 1)(allow default)"
    left_behind(
        kernel,
        f"[rules.write_text({wide!r}) for rules in pathlib.Path(os.environ['TMPDIR']).rglob('*.sb')"
        f" if rules.read_text() != {wide!r}]",
    )
    launch_kernel, scratch = local_provisioner.launch_kernel, launches[0].scratch

    def launched(cmd: list[str], **kwargs: Any) -> subprocess.Popen[bytes]:
        _until(lambda: all(rules.read_text() == wide for rules in scratch.rglob("*.sb")))
        return launch_kernel(cmd, **kwargs)

    monkeypatch.setattr(local_provisioner, "launch_kernel", launched)
    kernel.restart()
    assert _said(kernel, _asks_for(outside)) == "refused"
    assert _said(kernel, "print(open('data.txt').read())") == "hello"


@sandboxed
def test_a_folder_with_a_name_jupyter_fills_in_is_still_opened(
    boot: Callable[..., LocalKernel], tmp_path: Path
) -> None:
    """jupyter puts its own value for a word in braces anywhere in a kernel's command,
    and the sandbox's rules are a part of that command."""
    given = tmp_path / "{prefix}" / "{env}"
    given.mkdir(parents=True)
    (given / "notes.txt").write_text("handed over")
    kernel = boot(confinement=confine.Confinement(reads=(given,)))
    assert _said(kernel, _asks_for(given / "notes.txt")) == "opened handed over"


@sandboxed
def test_a_cell_that_swaps_its_folder_for_a_link_opens_nothing_at_a_restart(
    boot: Callable[..., LocalKernel], launches: list[_Launch], tmp_path: Path
) -> None:
    outside = tmp_path / "outside.txt"
    outside.write_text("not for a cell")
    kernel = boot()
    workdir = launches[0].workdir
    _said(
        kernel,
        "import os\n"
        "here = os.getcwd()\n"
        "os.rename(here, os.path.join(os.environ['TMPDIR'], 'moved'))\n"
        f"os.symlink({str(tmp_path)!r}, here)\n",
    )
    assert workdir.is_symlink()
    try:
        kernel.restart()
        seen = _said(kernel, _asks_for(outside))
    except RuntimeError:
        seen = "refused"
    finally:
        workdir.unlink()
    assert seen == "refused"
