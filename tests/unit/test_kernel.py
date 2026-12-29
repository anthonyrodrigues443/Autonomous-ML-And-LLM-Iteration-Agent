"""Tests for the StatefulKernel seam.

`LocalKernel` boots a real IPython kernel (offline, no key) — these prove state
persists across cells, errors are captured not raised, outputs are read back, and
timeouts are caught. `E2BKernel` is unit-tested with a fake sandbox; its live test
is opt-in.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

import pytest

from iterate.adapters.compute import kernel as compute_kernel
from iterate.adapters.compute.kernel import CellResult, E2BKernel, LocalKernel, StatefulKernel

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


# ─── LocalKernel (real kernel, offline) ──────────────────────────────────


@pytest.fixture
def kernel() -> Iterator[LocalKernel]:
    k = LocalKernel()
    k.start({"data.txt": b"hello"})
    try:
        yield k
    finally:
        k.close()


def test_local_kernel_state_persists_across_cells(kernel: LocalKernel) -> None:
    assert kernel.run_cell("x = 21", timeout=30).ok
    result = kernel.run_cell("print(x * 2)", timeout=30)  # x survives into the next cell
    assert result.ok, result.error
    assert result.stdout.strip() == "42"


def test_local_kernel_captures_error_and_survives(kernel: LocalKernel) -> None:
    result = kernel.run_cell("raise ValueError('boom')", timeout=30)
    assert not result.ok
    assert result.error is not None
    assert "boom" in result.error
    # the kernel is still usable after a cell error (feedback, not fatal)
    assert kernel.run_cell("print('alive')", timeout=30).stdout.strip() == "alive"


def test_local_kernel_reads_inputs_and_outputs(kernel: LocalKernel) -> None:
    # the input file written at start() is visible to the cell...
    read = kernel.run_cell("print(open('data.txt').read())", timeout=30)
    assert read.stdout.strip() == "hello"
    # ...and a file the cell writes is read back via read_output
    assert kernel.run_cell("open('out.txt','w').write('done')", timeout=30).ok
    assert kernel.read_output("out.txt") == b"done"
    assert kernel.read_output("missing.txt") is None


def test_local_kernel_captures_structured_outputs(kernel: LocalKernel) -> None:
    result = kernel.run_cell("print('hi')\n6 * 7", timeout=30)  # a stream + an execute_result
    assert result.ok, result.error
    kinds = [o["type"] for o in result.outputs]
    assert "stream" in kinds
    assert "execute_result" in kinds
    res = next(o for o in result.outputs if o["type"] == "execute_result")
    assert res["data"]["text/plain"] == "42"


def test_local_kernel_captures_error_output(kernel: LocalKernel) -> None:
    result = kernel.run_cell("undefined_name", timeout=30)
    assert not result.ok
    err = next(o for o in result.outputs if o["type"] == "error")
    assert err["ename"] == "NameError"


def test_namespace_summary_lists_defined_variables(kernel: LocalKernel) -> None:
    kernel.run_cell("import pandas as pd\ndf = pd.DataFrame({'a': [1, 2, 3]})\nk = 7", timeout=30)
    ns = kernel.namespace_summary()
    assert "df DataFrame (3, 1)" in ns  # the agent can see its own variables + shapes
    assert "k = 7" in ns


def test_the_list_holds_no_module_and_nothing_ipython_keeps_for_itself(
    kernel: LocalKernel,
) -> None:
    kernel.run_cell(
        "import json, os, numpy as np, pandas as pd\n"
        "from sklearn.linear_model import Ridge as _Ridge\n"
        "df = pd.DataFrame({'a': [1, 2, 3]})\n"
        "k = 7\n"
        "model = _Ridge().fit(df, [1, 2, 3])\n"
        "k",
        timeout=60,
    )
    assert kernel.namespace_summary().splitlines() == [
        "df DataFrame (3, 1)",
        "k = 7",
        "model Ridge (fitted model)",
    ]


def test_local_kernel_catches_timeout(kernel: LocalKernel) -> None:
    result = kernel.run_cell("import time; time.sleep(10)", timeout=1.0)
    assert result.timed_out
    assert not result.ok
    assert not result.restarted


def test_the_cell_after_a_timeout_runs(kernel: LocalKernel) -> None:
    """ipykernel ABORTS a request that arrives before the interrupted cell goes idle,
    and an aborted cell comes back as a success with no output, so the next cell
    silently did not run. Fails without the settle wait."""
    kernel.run_cell("import time; time.sleep(10)", timeout=1.0)
    result = kernel.run_cell("open('marker.txt', 'w').write('ran')\nprint('after')", timeout=30)
    assert result.ok, result.error
    assert result.stdout.strip() == "after"
    assert kernel.read_output("marker.txt") == b"ran"


def test_a_cell_that_swallows_the_interrupt_is_restarted_out_of_the_way(
    kernel: LocalKernel, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A bare `except:` catches the interrupt, so the cell keeps running and every
    request behind it would be aborted. The settle is shortened here; the cell itself
    ignores two interrupts and then ends."""
    monkeypatch.setattr(compute_kernel, "INTERRUPT_SETTLE_SECONDS", 1.0)
    kernel.run_cell("first = 1", timeout=30)
    result = kernel.run_cell(
        "import time\n"
        "for _ in range(40):\n"
        "    try:\n"
        "        time.sleep(0.2)\n"
        "    except:\n"
        "        pass\n",
        timeout=1.0,
    )
    assert result.timed_out
    assert result.restarted
    after = kernel.run_cell("print('first' in dir())", timeout=30)
    assert after.ok, after.error
    assert after.stdout.strip() == "False"  # the namespace is empty, as a restart leaves it


def test_a_python_that_ends_is_seen_at_once_and_started_again(kernel: LocalKernel) -> None:
    kernel.run_cell("first = 1", timeout=30)
    started = time.monotonic()
    result = kernel.run_cell("import os\nos._exit(1)", timeout=60)
    assert time.monotonic() - started < 20
    assert result.ended
    assert result.restarted
    assert not result.ok
    after = kernel.run_cell("print('first' in dir())", timeout=30)
    assert after.stdout.strip() == "False"


def test_a_list_of_variables_that_finds_python_ended_says_so(kernel: LocalKernel) -> None:
    kernel.run_cell("first = 1", timeout=30)
    assert "first" in (kernel.namespace_summary() or "")
    works_on = "exit()\nimport time\ntime.sleep(0.5)\nprint('worked on')"
    assert kernel.run_cell(works_on, timeout=30).stdout.strip() == "worked on"
    assert kernel.namespace_summary() is None
    assert kernel.run_cell("print('first' in dir())", timeout=30).stdout.strip() == "False"
    assert kernel.namespace_summary() == ""


def test_a_silent_cell_is_left_to_run(kernel: LocalKernel, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(compute_kernel, "SILENT_SECONDS", 0.05)
    result = kernel.run_cell("import time\ntime.sleep(0.6)\nprint('done')", timeout=30)
    assert result.ok
    assert result.stdout.strip() == "done"


def test_a_cell_that_asks_for_input_fails_and_does_not_wait(kernel: LocalKernel) -> None:
    started = time.monotonic()
    result = kernel.run_cell("name = input('which one? ')", timeout=60)
    assert time.monotonic() - started < 20
    assert result.error is not None
    assert "StdinNotImplementedError" in result.error
    assert kernel.run_cell("print('next')", timeout=30).stdout.strip() == "next"


def test_an_endless_print_is_kept_in_part_and_the_error_after_a_long_one_is_there(
    kernel: LocalKernel, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(compute_kernel, "MOST_KEPT", 5_000)
    endless = kernel.run_cell("while True: print('x' * 99)", timeout=1.0)
    assert endless.timed_out
    assert endless.stdout == ("x" * 99 + "\n") * 50 + compute_kernel.LEFT_OUT
    assert "".join(o["text"] for o in endless.outputs) == endless.stdout
    failed = kernel.run_cell("print('y' * 9_000)\nprint('z')\n1 / 0", timeout=30)
    assert failed.stdout == "y" * 5_000 + compute_kernel.LEFT_OUT
    assert failed.error is not None
    assert "ZeroDivisionError" in failed.error


def test_a_table_that_is_too_much_is_left_out_whole(
    kernel: LocalKernel, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(compute_kernel, "MOST_KEPT", 5_000)
    result = kernel.run_cell(
        "import pandas as pd\n"
        "print('first')\n"
        "display(pd.DataFrame({name: range(50) for name in 'abcdefgh'}))\n"
        "'last'",
        timeout=60,
    )
    assert [o["type"] for o in result.outputs] == ["stream", "stream"]
    assert result.stdout == "first\n" + compute_kernel.LEFT_OUT


# ─── install fallback (uv venvs ship without pip) ────────────────────────


class _Proc:
    def __init__(self, returncode: int, stderr: str = "") -> None:
        self.returncode = returncode
        self.stderr = stderr


def test_install_falls_back_to_uv_when_venv_has_no_pip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[list[str]] = []

    def fake_run(cmd: list[str], **kwargs: Any) -> _Proc:
        calls.append(list(cmd))
        if "pip" in cmd and cmd[0] != "/usr/local/bin/uv":
            return _Proc(1, "/x/python3: No module named pip")
        return _Proc(0)

    monkeypatch.setattr("subprocess.run", fake_run)
    monkeypatch.setattr("shutil.which", lambda name: "/usr/local/bin/uv")
    assert LocalKernel().install(["catboost"]) == ""
    assert calls[1][:3] == ["/usr/local/bin/uv", "pip", "install"]  # the fallback actually fired
    assert "catboost" in calls[1]


def test_install_bootstraps_ensurepip_when_uv_is_absent(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    calls: list[list[str]] = []
    pip_attempts = 0

    def fake_run(cmd: list[str], **kwargs: Any) -> _Proc:
        nonlocal pip_attempts
        calls.append(list(cmd))
        if "ensurepip" in cmd:
            return _Proc(0)
        pip_attempts += 1
        return _Proc(1, "No module named pip") if pip_attempts == 1 else _Proc(0)

    monkeypatch.setattr("subprocess.run", fake_run)
    monkeypatch.setattr("shutil.which", lambda name: None)
    assert LocalKernel().install(["xgboost"]) == ""
    assert any("ensurepip" in c for c in calls)


def test_install_returns_the_error_log_on_real_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # a genuine pip failure (package doesn't exist) must surface, not retry forever
    monkeypatch.setattr(
        "subprocess.run", lambda cmd, **kw: _Proc(1, "ERROR: no matching distribution")
    )
    log = LocalKernel().install(["no-such-package"])
    assert "no matching distribution" in log


# ─── E2BKernel (fake sandbox) ─────────────────────────────────────────────


class _FakeLogs:
    def __init__(self, stdout: list[str], stderr: list[str]) -> None:
        self.stdout = stdout
        self.stderr = stderr


class _FakeExecution:
    def __init__(self, stdout: list[str], error: Any = None) -> None:
        self.logs = _FakeLogs(stdout, [])
        self.error = error


class _FakeSandbox:
    def __init__(self, store: dict[str, bytes]) -> None:
        self._store = store
        self.written: dict[str, bytes] = {}
        self.ran: list[str] = []
        self.killed = False
        self.timeouts: list[int] = []  # records every set_timeout (lease renewal)

    def set_timeout(self, timeout: int) -> None:
        self.timeouts.append(timeout)

    class _Files:
        def __init__(self, outer: _FakeSandbox) -> None:
            self._outer = outer

        def write(self, path: str, content: bytes) -> None:
            self._outer.written[path] = content

        def read(self, path: str, format: str = "bytes") -> bytes:
            if path not in self._outer._store:
                raise FileNotFoundError(path)
            return self._outer._store[path]

    @property
    def files(self) -> _FakeSandbox._Files:
        return _FakeSandbox._Files(self)

    def run_code(self, code: str, timeout: float | None = None) -> _FakeExecution:
        self.ran.append(code)
        return _FakeExecution(stdout=["ok\n"])

    def kill(self) -> None:
        self.killed = True


def test_e2b_string_traceback_is_normalized_to_lines() -> None:
    # e2b SDK v2 ships err.traceback as ONE string (v1 was a list): joining it
    # newlined every character, and the stored string traceback failed notebook
    # validation, crashing rendering at the end of the first live e2b run.
    class _Err:
        name = "ValueError"
        value = "inconsistent numbers of samples"
        traceback = "Traceback (most recent call last)\nValueError: inconsistent numbers of samples"

    class _ErroringSandbox(_FakeSandbox):
        def run_code(self, code: str, timeout: float | None = None) -> _FakeExecution:
            self.ran.append(code)
            return _FakeExecution(stdout=[], error=_Err())

    sandbox = _ErroringSandbox(store={})
    k = E2BKernel(sandbox_factory=lambda: sandbox)
    k.start({})
    result = k.run_cell("boom()", timeout=30)
    assert result.error is not None
    assert "ValueError: inconsistent numbers of samples" in result.error
    assert "\nV\na\nl" not in result.error  # not newlined per character
    error_outputs = [o for o in result.outputs if o["type"] == "error"]
    assert isinstance(error_outputs[0]["traceback"], list)
    assert len(error_outputs[0]["traceback"]) == 2


def test_e2b_bytearray_reads_come_back_as_real_bytes() -> None:
    # e2b SDK v2 returns a bytearray for format="bytes"; a bytearray is NOT bytes,
    # and the old str(data).encode() fallback collapsed a whole predictions file
    # into one literal "bytearray(b'...')" line (caught on the first live run).
    sandbox = _FakeSandbox(store={"/home/user/preds.csv": bytearray(b"0\n1\n0\n")})  # type: ignore[dict-item]
    k = E2BKernel(sandbox_factory=lambda: sandbox)
    k.start({"train.csv": b"x,y"})
    data = k.read_output("preds.csv")
    assert data == b"0\n1\n0\n"
    assert isinstance(data, bytes)


def test_e2b_kernel_reuses_one_sandbox_across_cells() -> None:
    sandbox = _FakeSandbox(store={"/home/user/preds.csv": b"0\n1\n"})
    k = E2BKernel(sandbox_factory=lambda: sandbox)
    k.start({"train.csv": b"x,y"})
    k.run_cell("a = 1", timeout=30)
    k.run_cell("b = 2", timeout=30)
    assert sandbox.written == {"/home/user/train.csv": b"x,y"}
    assert sandbox.ran == ["a = 1", "b = 2"]  # same sandbox, state persists
    assert k.read_output("preds.csv") == b"0\n1\n"
    k.close()
    assert sandbox.killed


def test_e2b_kernel_renews_the_lease_on_start_and_every_cell() -> None:
    # e2b's 300s default would kill a long session mid-run; the kernel slides the
    # lease on start and before each cell/install so it lives while the work does.
    sandbox = _FakeSandbox(store={})
    k = E2BKernel(lease_seconds=900.0, sandbox_factory=lambda: sandbox)
    k.start({"train.csv": b"x,y"})  # renew #1, off the 300s default immediately
    k.run_cell("a = 1", timeout=30)  # renew #2
    k.install(["xgboost"])  # renew #3 (a cold wheel install must not let it lapse)
    assert sandbox.timeouts == [900, 900, 900]  # always slid to the full lease


def test_e2b_lease_renewal_is_best_effort_and_never_breaks_a_cell() -> None:
    # a keepalive hiccup must not fail the cell; a truly dead sandbox surfaces on
    # run_code, not on set_timeout.
    class _FlakyTimeout(_FakeSandbox):
        def set_timeout(self, timeout: int) -> None:
            raise RuntimeError("transient keepalive failure")

    sandbox = _FlakyTimeout(store={})
    k = E2BKernel(sandbox_factory=lambda: sandbox)
    k.start({})
    assert k.run_cell("a = 1", timeout=30).ok  # cell still runs despite set_timeout raising


def test_restart_empties_the_namespace_and_keeps_the_working_directory() -> None:
    k = LocalKernel()
    k.start({"meta.json": b"{}"})
    try:
        assert k.run_cell("kept = 42\nopen('mine.txt', 'w').write('x')", timeout=30).ok
        k.restart()
        after = k.run_cell(
            "print('kept' in dir(), sorted(__import__('os').listdir('.')))", timeout=30
        )
        assert after.stdout.strip() == "False ['meta.json', 'mine.txt']"
    finally:
        k.close()


def test_loaded_modules_lists_what_the_kernel_imported_and_nothing_it_did_not() -> None:
    k = LocalKernel()
    k.start({})
    try:
        before = k.loaded_modules() or []
        assert k.run_cell("import mailbox", timeout=30).ok
        namespace = k.namespace_summary()
        after = k.loaded_modules() or []
        assert "mailbox" in after
        assert "mailbox" not in before
        assert k.namespace_summary() == namespace
    finally:
        k.close()


def test_a_kernel_never_started_cannot_restart_or_list_modules() -> None:
    k = LocalKernel()
    assert k.loaded_modules() is None
    with pytest.raises(RuntimeError, match="not started"):
        k.restart()


def test_an_e2b_kernel_lists_no_modules_names_no_block_and_never_restarts() -> None:
    k = E2BKernel(sandbox_factory=lambda: _FakeSandbox(store={}))
    k.start({})
    assert k.loaded_modules() is None
    assert k.blocked("PermissionError: [Errno 1] Operation not permitted: '/etc/x'") is None
    with pytest.raises(NotImplementedError):
        k.restart()


def test_both_kernels_satisfy_the_protocol() -> None:
    assert isinstance(LocalKernel(), StatefulKernel)
    assert isinstance(E2BKernel(), StatefulKernel)


def test_cell_result_ok_logic() -> None:
    assert CellResult("", "").ok
    assert not CellResult("", "", error="boom").ok
    assert not CellResult("", "", timed_out=True).ok


@pytest.mark.unit
def test_a_chatty_cell_still_hits_the_cell_timeout() -> None:
    """`timeout` bounds the CELL, not the gap between its messages.

    Waiting the full timeout for each NEXT message resets the clock on every print,
    so a cell that reports progress can run indefinitely. Measured on the prompt
    path: a heartbeat every 10% of a pass let cells reach 838s against a 600s limit
    and consume a whole session's budget.
    """
    from iterate.adapters.compute.kernel import LocalKernel

    kernel = LocalKernel()
    kernel.start({})
    try:
        started = time.monotonic()
        result = kernel.run_cell(
            "import time\n"
            "for _i in range(200):\n"
            "    print('still working', _i, flush=True)\n"
            "    time.sleep(0.2)\n",
            timeout=2.0,
        )
        elapsed = time.monotonic() - started
    finally:
        kernel.close()

    assert result.timed_out, "a cell printing steadily was never cut off"
    # The cell wants 40s. Bounded by its own deadline it must stop near 2s, with
    # slack for kernel round-trips rather than for the 0.2s print interval.
    assert elapsed < 15.0, f"cell ran {elapsed:.1f}s against a 2s timeout"


# ─── the plain install pins every installed version (Sprint 4 Day 5) ─────────


def test_local_install_pins_every_installed_distribution(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib.metadata
    from pathlib import Path

    seen: list[list[str]] = []

    def fake_run(cmd: list[str], **kwargs: Any) -> _Proc:
        seen.append(Path(cmd[cmd.index("-c") + 1]).read_text().split())
        return _Proc(0)

    monkeypatch.setattr("subprocess.run", fake_run)
    assert LocalKernel().install(["catboost"]) == ""
    [pins] = seen
    assert f"pandas=={importlib.metadata.version('pandas')}" in pins
    assert len(pins) == len({d.metadata["Name"] for d in importlib.metadata.distributions()})


def test_local_install_refuses_torch_before_running_anything(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def never(*a: Any, **k: Any) -> None:
        pytest.fail("an installer ran")

    monkeypatch.setattr("subprocess.run", never)
    assert LocalKernel().install(["torch"]) == "torch never changes during a run"
    assert LocalKernel().install(["torchvision>=0.24"]) == "torchvision never changes during a run"
