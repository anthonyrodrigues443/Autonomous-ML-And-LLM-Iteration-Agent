"""Stateful kernels: a live namespace that persists across cells.

`LocalKernel` is an IPython kernel on this machine, confined to its own folder where
the platform can enforce it (see `confine`); `E2BKernel` is one sandbox reused across
cells. `run_cell` never raises on a failing cell; the traceback is returned. Holdout
labels are never written into the kernel's working directory, so scoring stays
host-side.
"""

from __future__ import annotations

import contextlib
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any, Protocol, runtime_checkable

from iterate.adapters.compute import confine

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_EPERM_PATH = re.compile(r"\[Errno 1\] Operation not permitted: '([^']+)'")
# How long an interrupted cell is given to stop. ipykernel aborts an execute request
# that arrives before the stopped cell goes idle, and the aborted cell comes back as a
# success with no output, so the next cell silently does not run.
INTERRUPT_SETTLE_SECONDS = 10.0
# How long a started kernel is given to answer.
START_SECONDS = 60.0
# How long a message to it may wait to be handed over. A live kernel takes one at once.
SEND_SECONDS = 5.0
# How long a cell may be silent before its process is looked at.
SILENT_SECONDS = 1.0
# The characters kept of what a cell puts out, its pictures too: an endless print fills the
# memory of the run and its notebook.
MOST_KEPT = 10_000_000
LEFT_OUT = "\n(the rest of what this cell put out is left out)\n"
# ipykernel 7.4 writes this in the middle of every start, so it is never why one failed.
_UNENCRYPTED = "Kernel is running over TCP without encryption"

# Cells get none of the harness's own keys. A prompt kernel gets only its target's key.
KERNEL_SECRETS = frozenset(
    {
        "ITERATE_BACKEND_URL",
        "ITERATE_BACKEND_API_KEY",
        "ITERATE_TARGET_API_KEY",
        "E2B_API_KEY",
        "KAGGLE_USERNAME",
        "KAGGLE_KEY",
        "GROQ_API_KEY",
        "TOGETHER_API_KEY",
        "DEEPSEEK_API_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "GCP_PRICING_API_KEY",
        "OPENALEX_API_KEY",
        "NOTION_API_KEY",
        "SLACK_WEBHOOK_URL",
        "LANGFUSE_PUBLIC_KEY",
        "LANGFUSE_SECRET_KEY",
    }
)

# A name reads as a secret when one of these is a whole word of it, between underscores:
# TOKENIZERS_PARALLELISM holds no token.
_SECRET_WORDS = frozenset(
    {
        *("KEY", "APIKEY", "TOKEN", "PAT", "SECRET", "SECRETS", "CREDENTIALS"),
        *("PASSWORD", "PASSWD", "PWD", "WEBHOOK"),
    }
)
# Gated weights download with the first two, and a cell downloads weights. The third is
# a switch that keeps the token from being sent, not a token.
_KEPT = frozenset({"HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_HUB_DISABLE_IMPLICIT_TOKEN"})
KEY_HIDDEN = "[key hidden]"
# No provider's key is this short, and hiding a word of a few letters would eat the
# output it happens to sit in.
_SHORTEST_KEY = 8
# What of a key is enough to know it by: a cut key is still most of a key.
_KEY_HEAD = 12


def is_secret(name: str) -> bool:
    """Whether a variable of the host's is kept out of every kernel."""
    upper = name.upper()
    if upper in _KEPT:
        return False
    return (
        upper in KERNEL_SECRETS
        # Every one the Anthropic SDK reads by itself: an address, a profile, headers.
        or upper.startswith("ANTHROPIC_")
        or not _SECRET_WORDS.isdisjoint(upper.split("_"))
    )


def _shape_of(key: str) -> re.Pattern[str]:
    """The key, whole or cut short after its first characters."""
    if len(key) <= _KEY_HEAD:
        return re.compile(re.escape(key))
    return re.compile(re.escape(key[:_KEY_HEAD]) + r"[A-Za-z0-9_.\-]*")


def _without(value: Any, key: re.Pattern[str]) -> Any:
    """Every string inside a cell's outputs, names and values, with the key taken out."""
    if isinstance(value, str):
        return key.sub(KEY_HIDDEN, value)
    if isinstance(value, list):
        return [_without(item, key) for item in value]
    if isinstance(value, dict):
        return {_without(name, key): _without(item, key) for name, item in value.items()}
    return value


def _joined(outputs: list[dict[str, Any]], key: re.Pattern[str]) -> list[dict[str, Any]]:
    """The outputs as the delivered notebook shows them, where a key could be put back
    together: neighbouring stream outputs of one name as one output, a stream whose
    pieces hold the key between them as one output, and a traceback without its colour
    codes when the key sits under them."""
    joined: list[dict[str, Any]] = []
    for output in outputs:
        last = joined[-1] if joined else None
        if (
            last is not None
            and last.get("type") == output.get("type") == "stream"
            and last.get("name", "stdout") == output.get("name", "stdout")
        ):
            last["text"] = f"{last.get('text', '')}{output.get('text', '')}"
        else:
            joined.append(dict(output))
    for name in {o.get("name", "stdout") for o in joined if o.get("type") == "stream"}:
        pieces = [
            o for o in joined if o.get("type") == "stream" and o.get("name", "stdout") == name
        ]
        if len(pieces) > 1 and not any(key.search(str(o.get("text", ""))) for o in pieces):
            whole = "".join(str(o.get("text", "")) for o in pieces)
            if key.search(whole):
                pieces[0]["text"] = whole
                joined = [o for o in joined if not any(o is later for later in pieces[1:])]
    for output in joined:
        lines = output.get("traceback")
        if output.get("type") == "error" and isinstance(lines, list):
            plain = [_strip_ansi(str(line)) for line in lines]
            if key.search("\n".join(plain)) and not key.search("\n".join(map(str, lines))):
                output["traceback"] = plain
    return joined


# Introspects the live namespace so the agent can see what it has defined (and not
# re-import / re-derive / mis-name). Defensive per-variable; skips functions, modules, whose
# text holds a path of this machine, and In and Out, which IPython keeps for itself.
_NS_SNIPPET = (
    "for _k in sorted(k for k in list(globals()) if not k.startswith('_')):\n"
    "    try:\n"
    "        import pandas as _pd\n"
    "        _v = globals()[_k]\n"
    "        if _k in ('In', 'Out') or isinstance(_v, type(_pd)): continue\n"
    "        if isinstance(_v, _pd.DataFrame): print(_k, 'DataFrame', tuple(_v.shape))\n"
    "        elif isinstance(_v, _pd.Series): print(_k, 'Series len', len(_v))\n"
    "        elif hasattr(_v, 'shape'): print(_k, type(_v).__name__, tuple(getattr(_v, 'shape')))\n"
    "        elif hasattr(_v, 'predict'): print(_k, type(_v).__name__, '(fitted model)')\n"
    "        elif type(_v).__module__ == 'builtins' and not callable(_v):\n"
    "            print(_k, '=', repr(_v)[:40])\n"
    "    except Exception: pass\n"
)

_MODULES_SNIPPET = (
    "(lambda: print(__import__('json').dumps(sorted("
    "{m.partition('.')[0] for m in list(__import__('sys').modules)}))))()\n"
)


def _strip_ansi(text: str) -> str:
    """IPython tracebacks come colour-coded; strip the escapes for clean feedback."""
    return _ANSI.sub("", text)


def _last_line(file: IO[bytes]) -> str:
    """The last line of an open file that says anything of a failed start, or an empty
    string. The process shares the file's position, so it is read without moving it."""
    said = os.pread(file.fileno(), os.fstat(file.fileno()).st_size, 0)
    lines = _strip_ansi(said.decode("utf-8", errors="replace")).splitlines()
    told = (line.strip() for line in reversed(lines) if _UNENCRYPTED not in line)
    return next((line for line in told if line), "")


@dataclass(frozen=True)
class Blocked:
    """A path a confined cell was refused outside its folder. ``program`` is set when
    the refusal was to run it."""

    path: str
    program: bool


@dataclass(frozen=True)
class CellResult:
    """The outcome of running one cell: its streams, any error, and the structured
    outputs (stream / execute_result / display_data / error) as nbformat-ready dicts,
    so the session can be rendered as a genuinely *executed* notebook."""

    stdout: str
    stderr: str
    error: str | None = None  # the exception/traceback if the cell raised
    timed_out: bool = False
    outputs: list[dict[str, Any]] = field(default_factory=list)
    # The cell would not stop when it was interrupted, so the kernel was restarted
    # under it and the namespace is empty.
    restarted: bool = False
    # Python itself was gone before the cell was done. It counts as timed out and
    # restarted too.
    ended: bool = False

    @property
    def ok(self) -> bool:
        return self.error is None and not self.timed_out


@runtime_checkable
class StatefulKernel(Protocol):
    """A live kernel whose namespace persists across `run_cell` calls."""

    def start(self, inputs: dict[str, bytes]) -> None:
        """Boot the kernel with ``inputs`` present in its working directory."""
        ...

    def run_cell(self, code: str, *, timeout: float) -> CellResult:
        """Execute one cell. MUST capture a failing cell (error/timeout) in the
        `CellResult`, never raise — a traceback is feedback for the next cell."""
        ...

    def install(self, packages: list[str]) -> str:
        """Install packages into the kernel's environment (install-on-demand for a
        missing import). Returns "" on success, else an error log. Best-effort."""
        ...

    def loaded_modules(self) -> list[str] | None:
        """Top-level names of every module the kernel process has imported, or None
        when they cannot be read."""
        ...

    def restart(self) -> None:
        """Restart the kernel process in place: same working directory, empty namespace."""
        ...

    def blocked(self, error: str | None) -> Blocked | None:
        """What a confined cell was refused outside its folder, or None."""
        ...

    def namespace_summary(self) -> str | None:
        """A compact listing of the user-defined variables currently live (names +
        shapes/types), so the agent builds on what exists instead of re-deriving or
        mis-naming it. Empty string if unavailable. None where Python had ended by the time
        it was asked, and was started again with none of them."""
        ...

    def read_output(self, name: str) -> bytes | None:
        """Read a file the session wrote (e.g. predictions.csv), or None if absent."""
        ...

    def keepalive(self) -> None:
        """Keep an idle kernel from being reaped (a paused session runs no cells,
        so a leased sandbox would expire mid-pause). Best-effort; local no-op."""
        ...

    def close(self) -> None:
        """Tear the kernel down and clean up."""
        ...


class LocalKernel:
    """A real IPython kernel on this machine, confined where the platform allows."""

    def __init__(
        self,
        *,
        confinement: confine.Confinement | None = None,
        target_key: str | None = None,
        env: Mapping[str, str] | None = None,
    ) -> None:
        # The one door for the target's key is `target_key`: a name the scrub would
        # keep out never rides in here.
        if refused := sorted(name for name in env or {} if is_secret(name)):
            raise ValueError(
                f"{', '.join(refused)} reads as a secret, and a kernel is handed no secret "
                "but its target's key"
            )
        self._confinement = confinement or confine.Confinement()
        self._target_key = target_key
        self._env = dict(env or {})
        self._confined: bool | None = None
        self._programs: frozenset[str] = frozenset()
        self._process_env: dict[str, str] = {}
        self._profile: str | None = None
        self._km: Any = None
        self._kc: Any = None
        self._tmp: tempfile.TemporaryDirectory[str] | None = None
        self._scratch: tempfile.TemporaryDirectory[str] | None = None
        self._starts: tempfile.TemporaryDirectory[str] | None = None
        self._workdir: Path | None = None

    @property
    def confined(self) -> bool:
        if self._confined is None:
            self._confined = confine.sandbox_available()
        return self._confined

    @confined.setter
    def confined(self, value: bool) -> None:
        self._confined = value

    def start(self, inputs: dict[str, bytes]) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="iterate-kernel-")
        self._workdir = Path(self._tmp.name)
        for name, content in inputs.items():
            (self._workdir / name).write_bytes(content)
        # torch_shm_manager binds a unix socket under TMPDIR, capped at 104 bytes.
        self._scratch = tempfile.TemporaryDirectory(prefix="itk-", dir="/tmp")
        scratch = Path(os.path.realpath(self._scratch.name))
        # A confined cell can read in here and not write: the harness has no sandbox, and
        # would write the next connection file through a link left in its place.
        self._starts = tempfile.TemporaryDirectory(prefix="iterate-start-")
        env = {k: v for k, v in os.environ.items() if k != "OLDPWD" and not is_secret(k)}
        env |= self._env
        env |= {
            "PWD": os.path.realpath(self._workdir),
            "TMPDIR": str(scratch),
            "JOBLIB_TEMP_FOLDER": str(scratch),
            "IPYTHONDIR": str(scratch / "ipython"),
        }
        if self._target_key:
            env["ITERATE_TARGET_API_KEY"] = self._target_key
        weights = self._confinement.weights
        if self.confined and weights is not None:
            env = {k: v for k, v in env.items() if k not in confine.WEIGHTS_OVERRIDES}
            # The sandbox lets a cell create inside the folder, never its parent.
            weights.mkdir(parents=True, exist_ok=True)
            env |= confine.weights_env(weights)
        self._process_env = env
        # Made once, before any cell runs: a cell can put a link where its folder was, and
        # a profile made at a restart would open what the link points at.
        self._profile = None
        if self.confined:
            self._programs = confine.installer_paths()
            reads = (*self._confinement.reads, Path(self._starts.name))
            self._profile = confine.profile(
                self._workdir, scratch, replace(self._confinement, reads=reads)
            )
        try:
            self._boot_or_retry()
        except BaseException:
            self.close()
            raise

    def _boot_or_retry(self) -> None:
        try:
            self._boot()
        except RuntimeError:
            # Another process can take a port between its pick and the kernel's bind.
            self._boot()

    def _boot(self) -> None:
        """Start one kernel process and wait until it answers, or raise with its last line.

        Every start has ports and a folder of its own: a killed kernel can still hold its
        ports, and with no sandbox a cell can write over the file its kernel was started
        from. That connection file is alone in there: the sandbox's rules are handed over
        as text and the process's stderr goes to a file with no name, so no cell can change
        the rules or put a link where the harness writes. Nothing goes to the terminal, and
        what a cell prints comes back over the session."""
        import zmq
        from jupyter_client.manager import KernelManager

        assert self._starts is not None
        folder = Path(tempfile.mkdtemp(prefix="kernel-", dir=self._starts.name))
        # Pin the kernel to THIS interpreter. The registered "python3" kernelspec
        # can be a different environment, and `install()` pip-installs into
        # sys.executable.
        argv = [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"]
        if self._profile is not None:
            # jupyter fills in any {word} of the command, and a path can hold one.
            rules = self._profile.replace("{", "\\x7b")
            argv = [confine.SANDBOX_EXEC, "-p", rules, *argv]
        self._km = KernelManager(kernel_name="python3")
        self._km.connection_file = str(folder / "kernel.json")
        if self._km.kernel_spec is not None:  # no python3 kernelspec at all: fall back to default
            self._km.kernel_spec.argv = argv
        with tempfile.TemporaryFile() as stderr:
            try:
                self._km.start_kernel(
                    cwd=str(self._workdir),
                    env=self._process_env,
                    stdout=subprocess.DEVNULL,
                    stderr=stderr,
                )
                self._kc = self._km.client()
                # Nothing reads the heartbeat, and a stop that comes as its thread starts
                # waits for that thread for ever.
                self._kc.start_channels(hb=False)
                # Where another program answers on a kernel's port, zmq gives the channel up
                # and a send on it waits for ever, past the limit of the wait below.
                for channel in (self._kc.shell_channel, self._kc.control_channel):
                    channel.socket.setsockopt(zmq.SNDTIMEO, int(SEND_SECONDS * 1000))
                self._kc.wait_for_ready(timeout=START_SECONDS)
            except Exception as exc:
                # Read before the stop, which can make a process that hangs say more.
                last = self._hidden(CellResult("", _last_line(stderr))).stderr
                with contextlib.suppress(Exception):
                    self._stop()
                why = f"the kernel did not start: {exc}"
                raise RuntimeError(f"{why}. Its last line: {last}" if last else why) from exc

    def _stop(self) -> None:
        """End the kernel process and close the channels to it."""
        km, kc = self._km, self._kc
        self._km = self._kc = None
        # A Ctrl-C can land while a socket is being made. Only the traceback holds that one
        # then, and closing the others waits for it for ever.
        stopped_by = sys.exc_info()[1]
        if stopped_by is not None:
            traceback.clear_frames(stopped_by.__traceback__)
        try:
            if kc is not None:
                kc.stop_channels()
        finally:
            if km is not None:
                km.shutdown_kernel(now=True)

    def run_cell(self, code: str, *, timeout: float) -> CellResult:
        if self._kc is None or self._km is None:
            raise RuntimeError("kernel not started")
        # Nobody can type an answer, so input() has to fail and not to wait.
        msg_id = self._kc.execute(code, allow_stdin=False)
        out: list[str] = []
        err: list[str] = []
        error: str | None = None
        outputs: list[dict[str, Any]] = []
        kept = 0
        # `timeout` bounds the CELL. The per-message wait is what is left of the
        # cell's deadline, or a chatty cell resets the clock on every print.
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return self._stopped(msg_id, out, err, outputs)
            try:
                msg = self._kc.get_iopub_msg(timeout=min(remaining, SILENT_SECONDS))
            except queue.Empty:
                if self._km.is_alive():
                    continue
                return self._stopped(msg_id, out, err, outputs, ended=True)
            if msg.get("parent_header", {}).get("msg_id") != msg_id:
                continue  # a message from an earlier cell; ignore
            mtype = msg["msg_type"]
            content = msg["content"]
            if mtype in ("stream", "execute_result", "display_data"):
                if kept >= MOST_KEPT:
                    continue
                text = content.get("text", "")
                room = MOST_KEPT - kept
                kept += len(text) + sum(len(str(x)) for x in content.get("data", {}).values())
                if kept >= MOST_KEPT:
                    name = content.get("name", "stdout")
                    mtype, content = "stream", {"name": name, "text": text[:room] + LEFT_OUT}
            if mtype == "stream":
                (out if content.get("name") == "stdout" else err).append(content.get("text", ""))
                outputs.append(
                    {
                        "type": "stream",
                        "name": content.get("name", "stdout"),
                        "text": content.get("text", ""),
                    }
                )
            elif mtype == "execute_result":
                outputs.append(
                    {
                        "type": "execute_result",
                        "data": content.get("data", {}),
                        "metadata": content.get("metadata", {}),
                        "execution_count": content.get("execution_count"),
                    }
                )
            elif mtype == "display_data":
                outputs.append(
                    {
                        "type": "display_data",
                        "data": content.get("data", {}),
                        "metadata": content.get("metadata", {}),
                    }
                )
            elif mtype == "error":
                tb = "\n".join(content.get("traceback", []))
                error = _strip_ansi(tb) or f"{content.get('ename')}: {content.get('evalue')}"
                outputs.append(
                    {
                        "type": "error",
                        "ename": content.get("ename", ""),
                        "evalue": content.get("evalue", ""),
                        "traceback": content.get("traceback", []),
                    }
                )
            elif mtype == "status" and content.get("execution_state") == "idle":
                break
        return self._hidden(CellResult("".join(out), "".join(err), error=error, outputs=outputs))

    def _hidden(self, result: CellResult) -> CellResult:
        """The cell's result with the model under test's key taken out. A cell can read
        the one key it was handed, and what a cell prints goes to the harness model and
        into the delivered notebook."""
        if not self._target_key or len(self._target_key) < _SHORTEST_KEY:
            return result
        key = _shape_of(self._target_key)
        return CellResult(
            stdout=_without(result.stdout, key),
            stderr=_without(result.stderr, key),
            error=_without(result.error, key),
            timed_out=result.timed_out,
            outputs=_without(_joined(result.outputs, key), key),
            restarted=result.restarted,
            ended=result.ended,
        )

    def _stopped(
        self,
        msg_id: str,
        out: list[str],
        err: list[str],
        outputs: list[dict[str, Any]],
        *,
        ended: bool = False,
    ) -> CellResult:
        """End a cell that ran past its limit: interrupt it, and wait for it to stop.
        ``ended``: there is no process left to interrupt.

        A cell that swallows the interrupt (a bare `except:` around a training loop) is
        still running, so every request behind it would be aborted unrun. Restarting is
        the only way to give the next cell a kernel that answers."""
        restarted = ended or not self._interrupt(msg_id)
        if restarted:
            self.restart()
        return self._hidden(
            CellResult(
                "".join(out),
                "".join(err),
                timed_out=True,
                outputs=outputs,
                restarted=restarted,
                ended=ended,
            )
        )

    def _interrupt(self, msg_id: str) -> bool:
        """True once the interrupted cell has gone idle."""
        self._km.interrupt_kernel()
        deadline = time.monotonic() + INTERRUPT_SETTLE_SECONDS
        while (left := deadline - time.monotonic()) > 0:
            try:
                msg = self._kc.get_iopub_msg(timeout=left)
            except queue.Empty:
                break
            if (
                msg.get("parent_header", {}).get("msg_id") == msg_id
                and msg["msg_type"] == "status"
                and msg["content"].get("execution_state") == "idle"
            ):
                return True
        return False

    def install(self, packages: list[str]) -> str:
        from iterate.adapters.compute import deps

        if not packages:
            return ""
        with tempfile.TemporaryDirectory(prefix="iterate-pins-") as tmp:
            return deps.install(sys.executable, packages, deps.pin_everything(Path(tmp)))

    def loaded_modules(self) -> list[str] | None:
        if self._kc is None:
            return None
        result = self.run_cell(_MODULES_SNIPPET, timeout=15.0)
        if result.error or result.timed_out:
            return None
        try:
            return list(json.loads(result.stdout.strip().splitlines()[-1]))
        except (ValueError, IndexError):
            return None

    def restart(self) -> None:
        if self._km is None or self._kc is None:
            raise RuntimeError("kernel not started")
        self._stop()
        self._boot_or_retry()

    def blocked(self, error: str | None) -> Blocked | None:
        if not self.confined or not error or self._workdir is None:
            return None
        inside = os.path.realpath(self._workdir) + os.sep
        for found in _EPERM_PATH.finditer(error):
            named = found.group(1)
            real = os.path.realpath(self._workdir / named)
            # A program run by bare name is refused under the name the cell gave.
            on_path = shutil.which(named) if os.sep not in named else None
            if (os.path.realpath(on_path) if on_path else real) in self._programs:
                return Blocked(named, program=True)
            if not real.startswith(inside):
                return Blocked(named, program=False)
        return None

    def namespace_summary(self) -> str | None:
        if self._kc is None:
            return ""
        result = self.run_cell(_NS_SNIPPET, timeout=15.0)
        if result.restarted:
            return None
        return "" if result.error else result.stdout.strip()

    def read_output(self, name: str) -> bytes | None:
        if self._workdir is None:
            return None
        path = self._workdir / name
        if not path.exists():
            return None
        data = path.read_bytes()
        key = self._target_key
        if not key or len(key) < _SHORTEST_KEY:
            return data
        # What a cell wrote is delivered: a prompt, its answers. Text only: in a file
        # that is not text the longer word would move every byte behind it.
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            return data
        return _shape_of(key).sub(KEY_HIDDEN, text).encode("utf-8")

    def keepalive(self) -> None:
        """No-op: a local kernel subprocess survives idle time indefinitely."""

    def close(self) -> None:
        # Ending a kernel whose start was stopped half way raises, and a caller closes in a
        # `finally`: that error would take the place of the Ctrl-C.
        with contextlib.suppress(Exception):
            self._stop()
        for folder in (self._tmp, self._scratch, self._starts):
            if folder is not None:
                folder.cleanup()
        self._tmp = self._scratch = self._starts = self._workdir = None


class E2BKernel:
    """One ephemeral e2b sandbox reused across cells (isolated; needs E2B_API_KEY).

    The sandbox's `run_code` keeps Jupyter-kernel state across calls, so the same
    sandbox *is* the session. `sandbox_factory` is injectable for tests.
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        work_dir: str = "/home/user",
        lease_seconds: float = 900.0,
        sandbox_factory: Callable[[], Any] | None = None,
    ) -> None:
        self._api_key = api_key
        self._work_dir = work_dir
        # A sliding lease renewed on every cell: the default 300s sandbox lifetime
        # is shorter than a session, and a crash then orphans at most one lease.
        self._lease_seconds = lease_seconds
        self._sandbox_factory = sandbox_factory
        self._sandbox: Any = None

    def start(self, inputs: dict[str, bytes]) -> None:
        self._sandbox = self._make_sandbox()
        self._renew_lease()  # bump off the 300s default before any think-gap
        for name, content in inputs.items():
            self._sandbox.files.write(f"{self._work_dir}/{name}", content)

    def _renew_lease(self) -> None:
        """Slide the sandbox's expiry to now + lease_seconds. Best-effort: a dead
        sandbox surfaces on the next run_code, not here, so never fail a cell over
        a keepalive hiccup."""
        if self._sandbox is None:
            return
        setter = getattr(self._sandbox, "set_timeout", None)
        if callable(setter):
            with contextlib.suppress(Exception):
                setter(int(self._lease_seconds))

    def run_cell(self, code: str, *, timeout: float) -> CellResult:
        if self._sandbox is None:
            raise RuntimeError("kernel not started")
        self._renew_lease()
        execution = self._sandbox.run_code(code, timeout=timeout)
        stdout = "".join(execution.logs.stdout)
        stderr = "".join(execution.logs.stderr)
        outputs: list[dict[str, Any]] = []
        if stdout:
            outputs.append({"type": "stream", "name": "stdout", "text": stdout})
        if stderr:
            outputs.append({"type": "stream", "name": "stderr", "text": stderr})
        for result in getattr(execution, "results", None) or []:
            data: dict[str, str] = {}
            for attr, mime in (("text", "text/plain"), ("html", "text/html"), ("png", "image/png")):
                value = getattr(result, attr, None)
                if value:
                    data[mime] = value
            if data:
                outputs.append({"type": "display_data", "data": data, "metadata": {}})
        err = getattr(execution, "error", None)
        error = None
        if err is not None:
            # e2b SDK v2 ships the traceback as ONE string (v1 was a list). Joining
            # a string newlines every character, garbling the feedback the agent
            # debugs from, and a string traceback fails the notebook schema (both
            # caught on the first live cell-by-cell e2b run, 2026-07-12).
            tb = getattr(err, "traceback", None)
            if isinstance(tb, str):
                tb_lines = tb.splitlines()
            elif tb:
                tb_lines = [str(line) for line in tb]
            else:
                tb_lines = [str(getattr(err, "value", err))]
            error = _strip_ansi("\n".join(tb_lines)) or f"{getattr(err, 'name', 'Error')}"
            outputs.append(
                {
                    "type": "error",
                    "ename": getattr(err, "name", "Error"),
                    "evalue": str(getattr(err, "value", "")),
                    "traceback": tb_lines,
                }
            )
        return CellResult(stdout, stderr, error=error, outputs=outputs)

    def install(self, packages: list[str]) -> str:
        if self._sandbox is None or not packages:
            return ""
        self._renew_lease()  # a cold wheel install can be slow; don't let the lease lapse
        execution = self._sandbox.run_code(f"!pip install -q {' '.join(packages)}")
        return "".join(execution.logs.stderr)

    def loaded_modules(self) -> list[str] | None:
        return None

    def restart(self) -> None:
        raise NotImplementedError("an e2b session installs into its own sandbox and never restarts")

    def blocked(self, error: str | None) -> Blocked | None:
        return None

    def keepalive(self) -> None:
        """A paused session runs no cells, so the sliding lease (renewed only on
        activity) would reap the sandbox mid-pause; the pause loop ticks this."""
        self._renew_lease()

    def namespace_summary(self) -> str:
        if self._sandbox is None:
            return ""
        result = self.run_cell(_NS_SNIPPET, timeout=15.0)
        return "" if result.error else result.stdout.strip()

    def read_output(self, name: str) -> bytes | None:
        if self._sandbox is None:
            return None
        try:
            data = self._sandbox.files.read(f"{self._work_dir}/{name}", format="bytes")
        except Exception:
            return None
        # e2b SDK v2 returns a bytearray for format="bytes"; a bytearray is NOT
        # bytes, and str(bytearray(...)).encode() collapses a whole predictions
        # file into one literal line (caught live 2026-07-12).
        if isinstance(data, (bytes, bytearray)):
            return bytes(data)
        return str(data).encode()

    def close(self) -> None:
        if self._sandbox is not None:
            self._sandbox.kill()
            self._sandbox = None

    def _make_sandbox(self) -> Any:
        if self._sandbox_factory is not None:
            return self._sandbox_factory()
        try:
            from e2b_code_interpreter import Sandbox
        except ImportError as exc:  # pragma: no cover - e2b ships in core; defensive only
            raise RuntimeError(
                "e2b_code_interpreter failed to import; reinstall iterate-ai"
            ) from exc
        # e2b SDK v2: Sandbox.create(), not the constructor (see runner.py note).
        return Sandbox.create(api_key=self._api_key)


__all__ = ["KERNEL_SECRETS", "Blocked", "CellResult", "E2BKernel", "LocalKernel", "StatefulKernel"]
