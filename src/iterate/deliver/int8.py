"""The int8 copy of an image run's fit() winner, on the host.

The torch work runs in a child process, `python -m iterate.targets.quant`: torch and
lightgbm cannot share a process on macOS, so nothing here imports torch. This side
decides which winners qualify and whether the step fits the time left, hands the child
its image lists, scores what the child predicted through the scorer the session's own
score came from, and keeps the copy beside best_model.pt only when its score holds and it
breaks no bar of the run beside fp32's own answers. The copy is judged on the run's own
metric where higher is better and on accuracy when the run is scored on a loss, and it is
never priced: the run's serving price stays fp32's.
"""

from __future__ import annotations

import contextlib
import glob
import importlib.util
import json
import math
import os
import pickletools
import re
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from dataclasses import dataclass, replace
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeGuard

import numpy as np

from iterate.deliver import saved_model
from iterate.targets import net

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Mapping, Sequence

INT8_BACKBONES = net.INT8_BACKBONES
CAP_SECONDS = 600.0
CALIBRATION_IMAGES = 512
SUFFIX = ".int8.pt"
CHILD_MODULE = "iterate.targets.quant"
CANNOT_QUANTIZE = 3
MODEL_FILE = "model.int8.pt"
FP32_NPY = "fp32.npy"
INT8_NPY = "int8.npy"
STATUS_JSON = "status.json"
# Calibration through HistogramObserver costs several times a plain forward pass, and
# the child decodes and imports torch before its first image.
STARTUP_SECONDS = 20.0
HEADROOM = 2.5
ONE_POINT = 0.01
ERROR_SHARE = 0.25
SMALL_HOLDOUT = 2000
_ERRORS = frozenset({"accuracy", "balanced_accuracy"})
_PICKLE_LIMIT = 64 * 2**20
_TIE = 1e-9
_MOST_PLACES = 9
_LOG_TAIL = 300
_READ_ONLY = stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH
PRICED = "priced as fp32, since no int8 speed was measured on the machines the prices are for"
BY_HAND = "stopped by hand"
STOPPED = f"int8 copy skipped: {BY_HAND}"
_SHA256 = re.compile(r"[0-9a-f]{64}")
# A typed stop arrives on the input thread and a signal on the main thread, where the
# run's own Ctrl-C handler can ask for a stop while the main thread already holds the
# lock, so the lock is re-entrant.
_LOCK = threading.RLock()
_STATE: dict[str, Any] = {}
_STEP_KEYS = ("live", "stopped", "signal", "counted", "proc", "kills")
_KILLS = tuple(getattr(signal, name) for name in ("SIGTERM", "SIGHUP") if hasattr(signal, name))


@dataclass(frozen=True)
class Step:
    """What the run hands the step: the dataset the session was scored on, the session's
    own meta.json, the `time.monotonic()` at which --until ends, where generated code
    ran, whether the step is on at all, what to call when the user stops it by hand, and
    what says which bar of the run the copy's answers break beside fp32's, "" for none."""

    dataset: Any
    meta: Mapping[str, Any]
    deadline: float | None = None
    compute: str = "local"
    on: bool = True
    on_stop: Callable[[], None] | None = None
    breaks: Callable[[Sequence[Any], Sequence[Any]], str] | None = None


@dataclass(frozen=True)
class Outcome:
    """What the step left: the best.json block (None when the step never ran), the lines
    the summary prints after the serving lines, the copy when one was kept, and the kill
    signal that came while the step ran, for the run to send again once best.json says
    what the step left."""

    block: dict[str, Any] | None = None
    lines: tuple[str, ...] = ()
    path: Path | None = None
    killed_by: int | None = None


@dataclass(frozen=True)
class Verdict:
    """The keep rule's answer. `drop` is fp32's score less the int8 one, so a positive
    drop is a loss; `words` say both scores, the drop, and what was allowed."""

    kept: bool
    judged_on: str
    fp32: float | None
    int8: float | None
    drop: float | None
    allowed: float | None
    words: str


class _SkipError(Exception):
    """The step stops before any copy is made, for the reason in its text."""


class _NotMadeError(Exception):
    """The child ran and left no copy to judge, for the reason in its text."""


class _StoppedError(Exception):
    """A check found a stop by hand or a kill signal that came while the step ran."""


def copy_path(fp32: Path) -> Path:
    """best_model.pt's copy is best_model.int8.pt; --output's model.pt gets model.int8.pt."""
    return fp32.with_name(fp32.stem + SUFFIX)


def torch_here() -> bool:
    """Whether the child can import torch. Found without importing it."""
    try:
        return importlib.util.find_spec("torch") is not None
    except (ImportError, ValueError):
        return False


def allowed_drop(fp32: float) -> float:
    """A quarter of fp32's distance from a perfect score, which on accuracy is a quarter of
    its errors, and never over one point."""
    return max(0.0, min(ONE_POINT, ERROR_SHARE * (1.0 - fp32)))


def judged_as_itself(metric: str) -> bool:
    """Every classification metric where higher is better tops out at 1, so the margin
    reads the same on each; a loss has no top to measure a distance from."""
    from iterate.core import scoring

    name = scoring.split_name(metric)[0]
    return name in scoring.CLASSIFICATION_METRICS and scoring.direction(name) == "maximize"


def judge(
    metric: str,
    fp32: Mapping[str, float] | None,
    int8: Mapping[str, float] | None,
    *,
    holdout: int,
    recorded: float | None = None,
) -> Verdict:
    """One scheme and one calibration sample, so this reads the holdout once and picks
    nothing by it. A metric where higher is better, each topping out at 1, is judged as
    it is; a loss is judged on accuracy, with its own two values shown beside."""
    judged = metric if judged_as_itself(metric) else "accuracy"
    f, q = _finite(fp32, judged), _finite(int8, judged)
    if q is None:
        return Verdict(False, judged, f, None, None, None, "the int8 copy could not be scored")
    if f is None:
        return Verdict(
            False,
            judged,
            None,
            q,
            None,
            None,
            "fp32 could not be scored on the CPU, so the int8 copy has nothing to be held against",
        )
    allowed, drop = allowed_drop(f), f - q
    kept = drop <= allowed + _TIE
    places = _places(f, q, drop, allowed, kept=kept)
    notes = [f"recorded {recorded:.{places}f}"] if recorded is not None and judged == metric else []
    # One image moves accuracy by 1/N; it moves the other metrics by amounts that depend
    # on its class and on the rest of the holdout.
    if judged == "accuracy" and 0 < holdout < SMALL_HOLDOUT:
        notes.append(f"one image of {holdout:,} is {1 / holdout:.4f}")
    name = f"{judged} =" if " " in judged else judged
    words = f"{name} {q:.{places}f} on the CPU, {_compared(drop, places)} fp32's {f:.{places}f}"
    if notes:
        words += f" ({'; '.join(notes)})"
    if not kept:
        words += f", more than the {allowed:.{places}f} allowed ({_margin_basis(judged, f)})"
    if judged != metric:
        words += f", judged on accuracy for a {metric} run"
        pf, pq = _finite(fp32, metric), _finite(int8, metric)
        if pf is not None and pq is not None:
            words += f"; {metric} {pq:.4f} against fp32's {pf:.4f}"
            if recorded is not None:
                words += f" (recorded {recorded:.4f})"
    return Verdict(kept, judged, f, q, drop, allowed, words)


def calibration_list(
    paths: Sequence[str],
    labels: Sequence[Any],
    *,
    seed: int,
    holdout: Collection[str] = (),
    cap: int = CALIBRATION_IMAGES,
) -> list[str]:
    """Up to `cap` training images, each class in proportion to its share and at least
    one per class where the cap allows, drawn with the run's seed, in training order. A
    path the holdout also holds is never one: a copy is named by its bytes, so the same
    image in both halves is one file."""
    held = set(holdout)
    groups: dict[Any, list[int]] = {}
    for i, (path, label) in enumerate(zip(paths, labels, strict=True)):
        if path not in held:
            groups.setdefault(label, []).append(i)
    total = sum(len(rows) for rows in groups.values())
    if total <= cap:
        return [paths[i] for i in sorted(i for rows in groups.values() for i in rows)]
    floor = 1 if cap >= len(groups) else 0
    spare = {k: len(rows) - floor for k, rows in groups.items()}
    room = cap - floor * len(groups)
    pool = sum(spare.values())
    share = {k: room * n / pool if pool else 0.0 for k, n in spare.items()}
    take = {k: floor + math.floor(s) for k, s in share.items()}
    left = cap - sum(take.values())
    # Largest remainder first; sorted() is stable, so a tie goes to the earlier class.
    for k in sorted(groups, key=lambda k: -(share[k] - math.floor(share[k])))[:left]:
        take[k] += 1
    rng = np.random.default_rng(seed)
    chosen = [
        int(i)
        for k, rows in groups.items()
        for i in rng.permutation(np.asarray(rows, dtype=np.int64))[: take[k]]
    ]
    return [paths[i] for i in sorted(chosen)]


def estimate_seconds(
    backbone: str, image_size: int, *, holdout: int, calibration: int
) -> float | None:
    """Two passes over the holdout and one over the calibration images, at the price
    table's fp32 milliseconds an image for this network at this size, with headroom;
    None when the table has no row for the network."""
    from iterate.core import prices, serving

    table = prices.shipped().cpu_reference.backbone_ms.get(backbone)
    if not table or backbone not in serving.BACKBONE_SIZES:
        return None
    ms = serving._interpolate(table, serving.BACKBONE_SIZES[backbone][1], image_size)
    return STARTUP_SECONDS + HEADROOM * ms / 1000.0 * (2 * holdout + calibration)


def time_check(
    seconds: float, *, now: float, deadline: float | None, cap: float | None = None
) -> str | None:
    """Why the step would not fit, or None when it does: over the cap, or past --until."""
    cap = CAP_SECONDS if cap is None else cap
    if seconds > cap:
        return f"it would take {_about(seconds)} on the CPU, over the {cap / 60:g}-minute cap"
    if deadline is not None and now + seconds > deadline:
        left = deadline - now
        if left <= 0:
            return f"it would take {_about(seconds)} on the CPU, and --until has passed"
        return f"it would take {_about(seconds)} on the CPU, and --until ends in {_about(left)}"
    return None


def read_status(path: Path, *, classes: Sequence[Any]) -> dict[str, Any]:
    """The child's status.json, every field checked. A failed run needs only `ok` and
    its `reason`. Raises ValueError saying what is wrong."""
    try:
        status = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"{STATUS_JSON} could not be read: {exc}") from None
    if not isinstance(status, dict):
        raise ValueError(f"{STATUS_JSON} is not an object")
    ok, reason = status.get("ok"), status.get("reason")
    if not isinstance(ok, bool):
        raise ValueError(f"{STATUS_JSON} has no true or false 'ok'")
    if reason is not None and not isinstance(reason, str):
        raise ValueError(f"{STATUS_JSON}'s 'reason' is not text")
    if not ok:
        return status
    named = status.get("classes")
    if not isinstance(named, list) or sorted(map(repr, named)) != sorted(map(repr, classes)):
        raise ValueError(f"{STATUS_JSON} names classes {named!r}, not this run's {list(classes)!r}")
    if not _is_int(status.get("calibrated_on")) or status["calibrated_on"] < 1:
        raise ValueError(f"{STATUS_JSON} says it calibrated on {status.get('calibrated_on')!r}")
    for name, keys, check in (
        ("unreadable", ("calibration", "holdout"), _count),
        ("bytes", ("fp32", "int8"), _positive),
        ("seconds", ("calibrate", "fp32", "int8"), _duration),
    ):
        table = status.get(name)
        if not isinstance(table, dict) or not all(check(table.get(k)) for k in keys):
            raise ValueError(f"{STATUS_JSON}'s '{name}' is not {', '.join(keys)} as numbers")
    for name in ("engine", "scheme", "torch"):
        if not isinstance(status.get(name), str) or not status[name]:
            raise ValueError(f"{STATUS_JSON} has no '{name}'")
    return status


def read_outputs(
    folder: Path, *, rows: int, classes: Sequence[Any], named: Sequence[Any]
) -> tuple[np.ndarray, np.ndarray]:
    """fp32.npy and int8.npy as float64 probabilities, one row per holdout image and the
    columns in this run's class order; `named` is the order the child wrote them in."""
    order = [list(map(repr, named)).index(repr(c)) for c in classes]
    out = []
    for name in (FP32_NPY, INT8_NPY):
        try:
            values = np.load(folder / name, allow_pickle=False)
        except Exception as exc:
            raise ValueError(f"{name} could not be read: {exc}") from None
        if not isinstance(values, np.ndarray) or values.dtype.kind != "f":
            raise ValueError(f"{name} does not hold probabilities")
        if values.shape != (rows, len(classes)):
            raise ValueError(f"{name} is {values.shape}, not ({rows}, {len(classes)})")
        values = np.asarray(values, dtype=np.float64)[:, order]
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"{name} holds values that are not probabilities")
        if not np.allclose(values.sum(axis=1), 1.0, atol=1e-3):
            raise ValueError(f"{name}'s rows do not sum to 1")
        out.append(values)
    return out[0], out[1]


def written_by_iterate(path: Path) -> bool:
    """Whether `path` is an int8 copy iterate saved: a torch file whose metadata names
    the iterate_model key and the int8 scheme. Read from the archive's pickle opcodes,
    so nothing in the file runs and torch is not needed. A link is never one."""
    strings = _pickle_strings(path)
    return strings is not None and net.SAVED_KEY in strings and net.INT8_SCHEME in strings


def remove_stale(path: Path) -> bool:
    """Take away an int8 copy iterate left at `path`; any other file there stays, and a
    link there is neither followed nor removed."""
    if os.path.islink(path) or not path.is_file() or not written_by_iterate(path):
        return False
    with contextlib.suppress(OSError):
        saved_model._remove(path)
    return not os.path.lexists(path)


def clear_stale(copy: Path, *, writing: Path) -> tuple[str, ...]:
    """Called right before a new fp32 file goes to `writing`: an int8 copy iterate saved
    at `copy` is taken away, so it never sits beside an fp32 file it was not made from.
    A copy of another fp32 file beside it stays, as does any file iterate did not write.
    Returns the line that says what went, or nothing."""
    if not written_by_iterate(copy) or _made_from(copy, besides=writing) is not None:
        return ()
    source = _source_sha256(copy)
    replaced = source is not None and _sha256(writing) == source
    if not remove_stale(copy):
        return ()
    of = "the network this run replaced" if replaced else "a network no longer beside it"
    return (f"removed {copy}: the int8 copy an earlier run made of {of}",)


def stop_by_hand() -> bool:
    """A typed stop. While the step runs, its child is stopped now, and the step ends as
    a stop by hand on the main thread, which then finishes the run. With no step running
    it returns False, and one that has not started by then ends as stopped by hand,
    with nothing started."""
    with _LOCK:
        if not _STATE.get("live"):
            _STATE["quitting"] = True
            return False
        _STATE["stopped"] = True
        _kill_child()
    return True


def off(removed: tuple[str, ...] = ()) -> Outcome:
    """--no-int8, a hard quit, or a winner the step never looks at: no child and no
    block; `removed` is the line for an earlier run's copy, taken away before the new
    fp32 file was written."""
    return Outcome(lines=removed)


def resend(signum: int) -> None:
    """The kill signal the step held back, sent again with its default action once
    best.json says what the step left, so the run ends as the signal would have ended
    it."""
    with contextlib.suppress(ValueError, OSError):
        signal.signal(signum, signal.SIG_DFL)
    signal.raise_signal(signum)


def make(
    fp32: Path,
    recipe: Mapping[str, Any],
    *,
    step: Step,
    metric: str,
    recorded: float | None,
    say: Callable[[str], None],
    removed: tuple[str, ...] = (),
    record: Callable[[dict[str, Any]], object] | None = None,
) -> Outcome:
    """The step, end to end. `removed` is the line for an earlier run's copy, taken away
    before `fp32` was written. `record` writes the step's block into best.json; it runs
    before the run's own signal handlers are put back, so no stop or kill can come
    between the copy and best.json.

    From the moment the step's handlers are in, no signal raises. A Ctrl-C or a typed
    stop stops the child, and the step ends as a stop by hand at its next check and
    keeps the run going. SIGTERM or SIGHUP, where they would end the run, stop the child
    too, and the outcome carries the signal for the run to send again once best.json is
    written; a kill that comes once the copy is in place leaves it kept. After a typed
    stop that found no step running, the step starts nothing. The step raises nothing but
    what `record` raises: a failure is one line and no copy."""
    if not step.on or recipe.get("model"):
        return off(removed)
    with _LOCK:
        for key in _STEP_KEYS:
            _STATE.pop(key, None)
    before = _install()
    try:
        with _LOCK:
            quitting = bool(_STATE.get("quitting"))
            _STATE["live"] = not quitting
        if quitting:
            outcome = _stopped(step, say, removed)
        else:
            outcome = _make(
                fp32,
                copy_path(fp32),
                recipe,
                step=step,
                metric=metric,
                recorded=recorded,
                say=say,
                removed=removed,
            )
        if record is not None and outcome.block is not None:
            record(outcome.block)
    finally:
        with _LOCK:
            _STATE["live"] = False
            _STATE.pop("proc", None)
            kills = _STATE.get("kills", frozenset())
        # Kill signals go back first, so none is noted too late to be sent again; a Ctrl-C
        # the run handles goes back last, once a press after the step's last check counts
        # as the run's, and a press that came while it went back is counted then.
        first = {sig: h for sig, h in before.items() if sig in kills or sig != signal.SIGINT}
        _restore(first)
        killed_by = _late_press(step)
        _restore({sig: h for sig, h in before.items() if sig not in first})
        if killed_by is None:
            killed_by = _late_press(step)
    return outcome if killed_by is None else replace(outcome, killed_by=killed_by)


def _late_press(step: Step) -> int | None:
    """The kill signal the step noted, if one came; else a press it noted after its last
    check is counted as the run's, once."""
    with _LOCK:
        killed_by = _STATE.get("signal")
        late = killed_by is None and bool(_STATE.get("stopped")) and not _STATE.get("counted")
        if late:
            _STATE["counted"] = True
    if late and step.on_stop is not None:
        with contextlib.suppress(Exception):
            step.on_stop()
    return killed_by


def _make(
    fp32: Path,
    dst: Path,
    recipe: Mapping[str, Any],
    *,
    step: Step,
    metric: str,
    recorded: float | None,
    say: Callable[[str], None],
    removed: tuple[str, ...],
) -> Outcome:
    work: Path | None = None
    began = time.monotonic()
    try:
        plan = _plan(recipe, step, now=began)
        _checkpoint()
        say(
            f"making an int8 copy of {plan.backbone} at {plan.size} px: calibrating on "
            f"{len(plan.calibration):,} training images, then scoring {len(plan.holdout):,} "
            "holdout images on the CPU twice"
        )
        parent = dst.parent.resolve()
        work = Path(tempfile.mkdtemp(prefix=".iterate-int8-", dir=parent))
        status, fp32_out, int8_out = _run(plan, fp32, work, step)
        model = work / "out" / MODEL_FILE
        sizes = {"fp32": fp32.stat().st_size, "int8": _size(model)}
        if not sizes["int8"] or not written_by_iterate(model):
            raise _NotMadeError(f"its {MODEL_FILE} is not an int8 network iterate saved")
        if sizes["int8"] >= sizes["fp32"]:
            raise _NotMadeError(f"its {MODEL_FILE} is no smaller than {fp32.name}")
        average = step.meta.get("average")
        verdict = judge(
            metric,
            _scored(step.dataset, fp32_out, plan.classes, metric=metric, average=average),
            _scored(step.dataset, int8_out, plan.classes, metric=metric, average=average),
            holdout=len(plan.holdout),
            recorded=recorded,
        )
        if verdict.kept and step.breaks is not None:
            copy, full = (
                [plan.classes[i] for i in out.argmax(axis=1)] for out in (int8_out, fp32_out)
            )
            if broke := step.breaks(copy, full):
                verdict = replace(verdict, kept=False, words=f"{verdict.words}, but it {broke}")
        block = _judged_block(verdict, status, sizes, metric, holdout=len(plan.holdout))
        block["seconds"] = {
            "calibrate": status["seconds"]["calibrate"],
            "step": round(time.monotonic() - began, 1),
        }
        if not verdict.kept:
            return Outcome(block, (f"int8 copy not kept: {verdict.words}", *removed))
        if (why := _refused_at(dst, fp32)) is not None:
            block.update(kept=False, why=why)
            return Outcome(block, (f"int8 copy not saved: {why}", *removed))
        _checkpoint()
        _place(model, dst)
        line = (
            f"int8 copy: {verdict.words}; {_mb(sizes['int8'])} against {_mb(sizes['fp32'])}; "
            f"runs on the CPU only; {PRICED}"
        )
        return Outcome(block={**block, "artifact_path": str(dst)}, lines=(line,), path=dst)
    except _StoppedError:
        return _stopped(step, say, removed)
    except _SkipError as why:
        return Outcome(_skipped_block(str(why)), (f"int8 copy skipped: {why}", *removed))
    except _NotMadeError as why:
        return Outcome(_failed_block(str(why)), (f"int8 copy not made: {why}", *removed))
    except Exception as exc:
        broke = f"{type(exc).__name__}: {exc}"
        return Outcome(_failed_block(broke), (f"int8 copy not made: {broke}", *removed))
    finally:
        if work is not None:
            shutil.rmtree(work, ignore_errors=True)


def _stopped(step: Step, say: Callable[[str], None], removed: tuple[str, ...]) -> Outcome:
    """The step ended at a check: by a kill signal, named, or by hand, which counts as
    the run's press."""
    with _LOCK:
        signum = _STATE.get("signal")
        if signum is None:
            _STATE["counted"] = True
    if signum is not None:
        why = f"stopped by {_signal_name(signum)}"
        line = f"int8 copy skipped: {why}"
        with contextlib.suppress(Exception):
            say(line)
        return Outcome(_skipped_block(why), (line, *removed))
    with contextlib.suppress(Exception):
        say(STOPPED)
    if step.on_stop is not None:
        with contextlib.suppress(Exception):
            step.on_stop()
    return Outcome(_skipped_block(BY_HAND), (STOPPED, *removed))


@dataclass(frozen=True)
class _Plan:
    backbone: str
    size: int
    classes: list[Any]
    holdout: list[str]
    calibration: list[str]
    seed: int


def _plan(recipe: Mapping[str, Any], step: Step, *, now: float) -> _Plan:
    """What the child is handed, once the winner qualifies and the step fits the time
    left; _SkipError says why not."""
    backbone, size = _qualified(recipe, step)
    column = str(step.meta.get("image_column") or "image")
    held = [str(p) for p in step.dataset.test_features[column]]
    seed = _seed(step.meta)
    chosen = calibration_list(
        [str(p) for p in step.dataset.train_features[column]],
        list(step.dataset.train_target.tolist()),
        seed=seed,
        holdout=set(held),
    )
    if not chosen:
        raise _SkipError("no training image is left to calibrate on")
    holdout, calibration = [os.path.abspath(p) for p in held], [os.path.abspath(p) for p in chosen]
    # The child reads its lists with splitlines(), which breaks on more than \n and \r.
    if any(p.splitlines() != [p] for p in (*holdout, *calibration)):
        raise _SkipError("an image path holds a line break, which the child's lists cannot carry")
    seconds = estimate_seconds(backbone, size, holdout=len(holdout), calibration=len(calibration))
    if seconds is None:
        raise _SkipError(f"no CPU time is measured for {backbone} to plan the step by")
    if (late := time_check(seconds, now=now, deadline=step.deadline)) is not None:
        raise _SkipError(late)
    classes = list(step.meta.get("classes") or [])
    return _Plan(backbone, size, classes, holdout, calibration, seed)


def _run(
    plan: _Plan, fp32: Path, work: Path, step: Step
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """The child on its lists in `work`, and what it wrote, checked: its status and the
    fp32 and int8 probabilities. _NotMadeError says why there is nothing to judge."""
    out = work / "out"
    out.mkdir()
    (work / "calibration.txt").write_text(_lines(plan.calibration), encoding="utf-8")
    (work / "holdout.txt").write_text(_lines(plan.holdout), encoding="utf-8")
    timeout = CAP_SECONDS
    if step.deadline is not None:
        timeout = max(1.0, min(timeout, step.deadline - time.monotonic()))
    argv = [
        *_child_prefix(),
        *("--model", str(fp32.resolve())),
        *("--calibration", str(work / "calibration.txt")),
        *("--holdout", str(work / "holdout.txt")),
        *("--out", str(out)),
        *("--seed", str(plan.seed)),
        *("--parent", str(os.getpid())),
    ]
    _child(argv, work=work, timeout=timeout, capped=timeout >= CAP_SECONDS)
    try:
        status = read_status(out / STATUS_JSON, classes=plan.classes)
        if not status["ok"]:
            raise ValueError(f"{STATUS_JSON} says the step failed, and it exited with code 0")
        fp32_out, int8_out = read_outputs(
            out, rows=len(plan.holdout), classes=plan.classes, named=status["classes"]
        )
    except ValueError as exc:
        raise _NotMadeError(f"what the int8 step wrote could not be read: {exc}") from None
    return status, fp32_out, int8_out


def _install() -> dict[int, Any]:
    """The step's handler in place of the run's, on the main thread, for each signal whose
    handler would act: Ctrl-C unless it is ignored, and SIGTERM and SIGHUP where they
    would end the run. A SIGHUP that nohup ignores, or a handler the run set for one,
    stays as it is. Returns the handlers it replaced, to put back."""
    if threading.current_thread() is not threading.main_thread():
        return {}
    acting: dict[int, Any] = {}
    for sig in (signal.SIGINT, *_KILLS):
        current = signal.getsignal(sig)
        if (sig == signal.SIGINT and current not in (signal.SIG_IGN, None)) or (
            current == signal.SIG_DFL
        ):
            acting[sig] = current
    with _LOCK:
        # A signal whose own action is to end the process ends the run once the step has
        # cleaned up; a Ctrl-C the run handles stops the step alone.
        _STATE["kills"] = frozenset(sig for sig, now in acting.items() if now == signal.SIG_DFL)
    before: dict[int, Any] = {}
    for sig in acting:
        with contextlib.suppress(ValueError, OSError):
            before[sig] = signal.signal(sig, _caught)
    return before


def _caught(signum: int, frame: object) -> None:
    """The step's handler, which never raises: it notes what came, for the step to act on
    at its next check, and stops the child now."""
    with _LOCK:
        if signum in _STATE.get("kills", ()):
            _STATE.setdefault("signal", signum)
        else:
            _STATE["stopped"] = True
        _kill_child()


def _restore(handlers: Mapping[int, Any]) -> None:
    for sig, handler in handlers.items():
        with contextlib.suppress(ValueError, OSError, TypeError):
            signal.signal(sig, handler)


def _noted() -> bool:
    with _LOCK:
        return bool(_STATE.get("stopped")) or _STATE.get("signal") is not None


def _checkpoint() -> None:
    """Where the step acts on a stop or a kill that came since it last looked."""
    if _noted():
        raise _StoppedError


def _kill_child() -> None:
    with _LOCK:
        proc = _STATE.get("proc")
        if proc is not None and proc.returncode is None:
            _signal_kill(proc)


def _qualified(recipe: Mapping[str, Any], step: Step) -> tuple[str, int]:
    """The backbone and size of a winner the step makes a copy of; _SkipError says why not."""
    backbone = str(recipe.get("backbone") or "")
    if step.compute != "local":
        raise _SkipError("an e2b run has no torch on this machine to make it with")
    if recipe.get("layers") or backbone in ("simple_cnn", "layers_net"):
        name = "the layers= network" if recipe.get("layers") else backbone
        raise _SkipError(
            f"{name} is trained from zero, and v0.7 makes int8 copies of resnet18 and resnet50 only"
        )
    if backbone == "convnext_tiny":
        raise _SkipError("convnext_tiny has no static int8 path in torch's eager mode")
    if backbone not in INT8_BACKBONES:
        raise _SkipError(
            f"{backbone or 'this network'} has no int8 path here; v0.7 makes int8 copies of "
            "resnet18 and resnet50 only"
        )
    if step.meta.get("task") != "classification":
        raise _SkipError("an int8 copy of a number model is not judged in v0.7")
    size = recipe.get("image_size")
    if not _is_int(size) or size < 1:
        raise _SkipError("the winner's recipe names no image size")
    if not torch_here():
        raise _SkipError("torch is not installed in this Python, and the int8 step needs it")
    return backbone, size


def _child_prefix() -> list[str]:
    # -P: the folder the run started in is not put on sys.path, where a package of the
    # user's own named iterate would be imported in place of this one.
    return [sys.executable, "-P", "-m", CHILD_MODULE]


def _child(argv: list[str], *, work: Path, timeout: float, capped: bool) -> int:
    """Run the child in a process group of its own, so a Ctrl-C at the terminal reaches
    the host alone and the host decides what reaches the child. Its output goes to a log
    in the temp folder. Returns 0, raises _NotMadeError with the reason, or _StoppedError
    once a stop or a kill has ended it."""
    log = work / "child.log"
    group: dict[str, Any] = (
        {"creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)}
        if os.name == "nt"
        else {"process_group": 0}
    )
    # Started and registered under the lock: a typed stop that came first starts no
    # child, and a stop or a kill that came while it started, when no handler could
    # see the child yet, ends it as soon as it is registered.
    with _LOCK:
        _checkpoint()
        with log.open("wb") as sink:
            proc = subprocess.Popen(
                argv,
                cwd=work,
                stdin=subprocess.DEVNULL,
                stdout=sink,
                stderr=subprocess.STDOUT,
                **group,
            )
        _STATE["proc"] = proc
        came = _noted()
    try:
        if came:
            raise _StoppedError
        code = proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        _kill(proc)
        _checkpoint()
        limit = f"its {CAP_SECONDS / 60:g}-minute cap" if capped else "--until"
        raise _NotMadeError(f"the int8 step ran past {limit} and was stopped") from None
    except BaseException:
        _kill(proc)
        raise
    finally:
        with _LOCK:
            _STATE.pop("proc", None)
    _checkpoint()
    if code == 0:
        return 0
    if code == CANNOT_QUANTIZE:
        try:
            reason = read_status(work / "out" / STATUS_JSON, classes=()).get("reason")
        except ValueError:
            reason = None
        raise _NotMadeError(_one_line(reason or "") or "the network could not be made int8")
    tail = _tail(log)
    raise _NotMadeError(
        f"the int8 step failed with exit code {code}" + (f": {tail}" if tail else "")
    )


def _kill(proc: subprocess.Popen[bytes]) -> None:
    _signal_kill(proc)
    with contextlib.suppress(subprocess.TimeoutExpired):
        proc.wait(timeout=10)


def _signal_kill(proc: subprocess.Popen[bytes]) -> None:
    with contextlib.suppress(OSError):
        if os.name == "nt":
            proc.kill()
        else:
            os.killpg(proc.pid, signal.SIGKILL)


def _tail(log: Path) -> str:
    """The last line the child printed, which is where a traceback says what broke."""
    try:
        with log.open("rb") as handle:
            handle.seek(max(0, handle.seek(0, os.SEEK_END) - 64 * _LOG_TAIL))
            text = handle.read().decode("utf-8", errors="replace")
    except OSError:
        return ""
    return _one_line(next((line for line in reversed(text.splitlines()) if line.strip()), ""))


def _one_line(text: str) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= _LOG_TAIL else flat[: _LOG_TAIL - 3] + "..."


def _scored(
    dataset: Any, outputs: np.ndarray, classes: Sequence[Any], *, metric: str, average: Any
) -> dict[str, float] | None:
    """The values the session's scorer gives these probabilities, from CSV bytes made as
    the session writes predictions.csv and probabilities.csv; None when it cannot."""
    import pandas as pd

    from iterate.core import codegen

    totals = outputs.sum(axis=1, keepdims=True)
    out = np.divide(outputs, totals, out=np.zeros_like(outputs), where=totals > 0)
    predictions = pd.Series([classes[i] for i in out.argmax(1)])
    result = codegen.score_predictions(
        dataset,
        predictions.to_csv(index=False, header=False).encode(),
        metric=metric,
        experiment_id="int8",
        probabilities_csv=pd.DataFrame(out).to_csv(index=False, header=False).encode(),
        average=average,
    )
    return dict(result.metrics.values) if result.metrics is not None else None


def _judged_block(
    verdict: Verdict,
    status: Mapping[str, Any],
    sizes: Mapping[str, int],
    metric: str,
    *,
    holdout: int,
) -> dict[str, Any]:
    return {
        "kept": verdict.kept,
        "skipped": False,
        "why": verdict.words,
        "artifact_path": None,
        "metric": metric,
        "judged_on": verdict.judged_on,
        "score": verdict.int8,
        "fp32_score": verdict.fp32,
        "drop": verdict.drop,
        "allowed_drop": verdict.allowed,
        "holdout_images": holdout,
        "calibrated_on": status["calibrated_on"],
        "unreadable": dict(status["unreadable"]),
        "bytes": dict(sizes),
        "scheme": status["scheme"],
        "engine": status["engine"],
        "torch": status["torch"],
        "priced_as": "fp32",
    }


def _skipped_block(why: str) -> dict[str, Any]:
    return {"kept": False, "skipped": True, "why": why, "artifact_path": None}


def _failed_block(why: str) -> dict[str, Any]:
    return {"kept": False, "skipped": False, "why": why, "artifact_path": None}


def _refused_at(dst: Path, fp32: Path) -> str | None:
    """Why this run's copy may not go to `dst`, or None when it may: a file there that
    iterate did not write, which a link always is, or the copy of another fp32 file
    beside it."""
    if not os.path.lexists(dst):
        return None
    if not written_by_iterate(dst):
        return f"a file iterate did not write is at {dst}"
    if (owner := _made_from(dst, besides=fp32)) is not None:
        return f"{dst} is the int8 copy of {owner}, which this run did not replace"
    return None


def _made_from(copy: Path, *, besides: Path) -> Path | None:
    """The file beside `copy`, under its stem, that it records as the fp32 network it was
    made from, other than `besides` or `copy` under any name; None when no such file is
    there."""
    source = _source_sha256(copy)
    if source is None:
        return None
    stem = copy.name.removesuffix(SUFFIX)
    with contextlib.suppress(OSError):
        for found in sorted(copy.parent.glob(glob.escape(stem) + "*")):
            if found.stem != stem or _same(found, copy) or _same(found, besides):
                continue
            if _sha256(found) == source:
                return found
    return None


def _same(path: Path, other: Path) -> bool:
    """Whether `path` is the file named `other`: a link to it, or the same name in another
    case on a volume that ignores case. A link at `other` is that link, which delivery
    replaces, never the file it points to. When either is missing, whether the names match."""
    try:
        found, named = os.stat(path), os.lstat(other)
    except OSError:
        return path.name == other.name
    return (found.st_dev, found.st_ino) == (named.st_dev, named.st_ino)


def _source_sha256(path: Path) -> str | None:
    """The sha256 an int8 copy records of the fp32 file it was made from: the string that
    follows 'source_sha256' in its pickle."""
    for key, value in pairwise(_pickle_strings(path) or []):
        if key == "source_sha256" and _SHA256.fullmatch(value):
            return value
    return None


def _pickle_strings(path: Path) -> list[str] | None:
    """The strings in a torch file's pickle, in order, read from its opcodes; None for a
    link or for anything that is not such a file."""
    if os.path.islink(path):
        return None
    try:
        with zipfile.ZipFile(path) as archive:
            pickles = [
                n for n in archive.namelist() if n.endswith("/data.pkl") and n.count("/") == 1
            ]
            if len(pickles) != 1 or archive.getinfo(pickles[0]).file_size > _PICKLE_LIMIT:
                return None
            data = archive.read(pickles[0])
        return [arg for _, arg, _ in pickletools.genops(data) if isinstance(arg, str)]
    except Exception:
        return None


def _sha256(path: Path) -> str | None:
    try:
        return saved_model._sha256(path) if path.is_file() else None
    except OSError:
        return None


def _signal_name(signum: int) -> str:
    try:
        return signal.Signals(signum).name
    except ValueError:
        return f"signal {signum}"


def _place(src: Path, dst: Path) -> None:
    """Moved inside one volume, read-only as best_model.pt is."""
    if dst.exists():
        # Windows will not replace a read-only file.
        saved_model._chmod(dst, _READ_ONLY | stat.S_IWUSR)
    os.replace(src, dst)
    saved_model._chmod(dst, _READ_ONLY)


def _finite(values: Mapping[str, float] | None, name: str) -> float | None:
    value = (values or {}).get(name)
    return float(value) if _is_number(value) and math.isfinite(value) else None


def _places(fp32: float, int8: float, drop: float, allowed: float, *, kept: bool) -> int:
    """Four decimals, or the fewest more that keep the line from reading against itself:
    two scores that differ are shown apart, and a refused drop is shown over its margin."""
    for places in range(4, _MOST_PLACES):
        apart = abs(drop) <= _TIE or (
            round(fp32, places) != round(int8, places) and round(abs(drop), places) > 0
        )
        if apart and (kept or round(drop, places) > round(allowed, places)):
            return places
    return _MOST_PLACES


def _compared(drop: float, places: int) -> str:
    if abs(drop) <= _TIE:
        return "the same as"
    return f"{abs(drop):.{places}f} {'under' if drop > 0 else 'over'}"


def _margin_basis(judged: str, fp32: float) -> str:
    if ERROR_SHARE * (1.0 - fp32) >= ONE_POINT:
        return "one point, the most allowed"
    return (
        "a quarter of fp32's errors" if judged in _ERRORS else "a quarter of fp32's distance from 1"
    )


def _about(seconds: float) -> str:
    if seconds < 90:
        whole = max(1, round(seconds))
        return f"about {whole} second{'s' if whole > 1 else ''}"
    return f"about {math.ceil(seconds / 60)} minutes"


def _mb(size: int) -> str:
    return f"{size / 2**20:.1f} MB"


def _size(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0


def _seed(meta: Mapping[str, Any]) -> int:
    seed = meta.get("seed")
    return seed if _is_int(seed) else 42


def _lines(paths: Sequence[str]) -> str:
    return "".join(f"{p}\n" for p in paths)


def _is_int(value: Any) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> TypeGuard[int | float]:
    return isinstance(value, int | float) and not isinstance(value, bool)


def _count(value: Any) -> bool:
    return _is_int(value) and value >= 0


def _positive(value: Any) -> bool:
    return _is_int(value) and value > 0


def _duration(value: Any) -> bool:
    return _is_number(value) and math.isfinite(value) and value >= 0


__all__ = [
    "CALIBRATION_IMAGES",
    "CAP_SECONDS",
    "INT8_BACKBONES",
    "Outcome",
    "Step",
    "Verdict",
    "allowed_drop",
    "calibration_list",
    "clear_stale",
    "copy_path",
    "estimate_seconds",
    "judge",
    "judged_as_itself",
    "make",
    "off",
    "read_outputs",
    "read_status",
    "remove_stale",
    "resend",
    "stop_by_hand",
    "time_check",
    "torch_here",
    "written_by_iterate",
]
