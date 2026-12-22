"""The int8 copy of an image run's fit() network: the torch side.

Light like `net`: numpy, PIL and torch, which loads on first use, so `iterate.vision`
opens an int8 file without the agent. The host never does this torch work in its own
process, since torch and lightgbm cannot share one on macOS. It runs the entry at the
bottom as a child process:

    python -m iterate.targets.quant --model best_model.pt --calibration <file>
        --holdout <file> --out <folder> --seed <int> --parent <pid>

Each list file holds one image path per line. The child writes model.int8.pt, fp32.npy,
int8.npy and status.json into --out, a folder the run has made, and exits 0 when the
copy was made, 3 when this network cannot be made int8 (status.json says why) and
anything else on an error. --parent is the run's process id: the child stops once that
run is gone. It scores nothing: the host scores both outputs the way the run scored its
own.
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import glob
import hashlib
import importlib
import json
import os
import platform
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from iterate import vision
from iterate.targets import layers as arch
from iterate.targets import net
from iterate.targets.layers import RecipeError

if TYPE_CHECKING:
    from collections.abc import Generator, Mapping, Sequence

SCHEME = net.INT8_SCHEME
CALIBRATION_BATCH = 32
PREDICT_BATCH = 32
HOLDOUT_CHUNK = 256
DECODE_THREADS = 8
DECODE_CHUNK = 64
EXIT_REFUSED = 3
MODEL_FILE = "model.int8.pt"
FP32_FILE = "fp32.npy"
INT8_FILE = "int8.npy"
STATUS_FILE = "status.json"
_COPY_SUFFIX = ".int8.pt"
_ARM = frozenset({"arm64", "aarch64"})
_ENGINES_ARM = ("qnnpack", "x86", "fbgemm", "onednn")
_ENGINES_X86 = ("x86", "fbgemm", "onednn", "qnnpack")
# torch marks the eager int8 calls for removal and says so on each one. Matched by name,
# so every other warning still shows.
_NOTICES = (
    (DeprecationWarning, r"torch\.ao\.quantization is deprecated"),
    (UserWarning, r"torch\.quantize_per_tensor, torch\.quantize_per_channel and other quantized"),
    (UserWarning, r"TypedStorage is deprecated"),
)
# A skeleton is converted before its weights go in, so its observers have seen nothing.
_UNCALIBRATED = (UserWarning, r"must run observer before calling calculate_qparams")
# The run that started the child, as the run passed it: read from os.getppid() in the
# child, a run that died before `main` ran would never be seen to go. A run that quits
# through os._exit or is killed cannot stop the child, so the child stops itself once
# that run is gone: at its start, once torch is loaded, and between batches.
_PARENT: list[int] = []


class RefusedError(RuntimeError):
    """This network cannot be made int8 here: the child exits 3 with this as the reason."""


@contextlib.contextmanager
def quiet(*, uncalibrated: bool = False) -> Generator[None, None, None]:
    with warnings.catch_warnings():
        for category, message in (*_NOTICES, *((_UNCALIBRATED,) if uncalibrated else ())):
            warnings.filterwarnings("ignore", message=message, category=category)
        yield


def eager_int8_missing(torch: Any) -> str | None:
    """What this torch lacks to make or run an int8 copy, in words, or None."""
    try:
        tq = importlib.import_module("torch.ao.quantization")
    except ImportError:
        return "eager int8 quantization (torch.ao.quantization)"
    wanted = ("QConfig", "HistogramObserver", "PerChannelMinMaxObserver", "prepare", "convert")
    if not all(hasattr(tq, name) for name in wanted):
        return "eager int8 prepare and convert in torch.ao.quantization"
    try:
        tvq = importlib.import_module("torchvision.models.quantization")
    except ImportError:
        return "quantizable networks (torchvision.models.quantization)"
    if not all(hasattr(tvq, backbone) for backbone in net.INT8_BACKBONES):
        return "quantizable resnet18 and resnet50 in torchvision.models.quantization"
    if not [e for e in torch.backends.quantized.supported_engines if e != "none"]:
        return "int8 engine"
    return None


def pick_engine(torch: Any) -> str:
    """The int8 engine to run on. One already set is kept, except 'none', and onednn on a
    Mac: torch 2.16 starts there, so one set by hand looks the same. Those become the
    platform's: qnnpack on ARM, x86 or fbgemm on an x86 CPU."""
    quantized = torch.backends.quantized
    # torch 2.16 starts a Mac on onednn, which runs int8 far slower there than qnnpack.
    started_on = ("none", "onednn") if platform.system() == "Darwin" else ("none",)
    if quantized.engine not in started_on:
        return str(quantized.engine)
    supported = list(quantized.supported_engines)
    arm = platform.machine().lower() in _ARM
    for engine in _ENGINES_ARM if arm else _ENGINES_X86:
        if engine in supported:
            quantized.engine = engine
            return engine
    raise RefusedError(f"this torch has no int8 engine: it lists {supported}")


def qconfig(torch: Any) -> Any:
    """The one scheme, pinned rather than torch's default of the day: per-channel
    symmetric int8 weights, and activation scales fitted to 7 bits, as torch's
    reduce_range does for x86's fbgemm. Values past the calibrated range still come out
    as codes up to 255."""
    tq = torch.ao.quantization
    return tq.QConfig(
        activation=tq.HistogramObserver.with_args(
            dtype=torch.quint8, qscheme=torch.per_tensor_affine, quant_min=0, quant_max=127
        ),
        weight=tq.PerChannelMinMaxObserver.with_args(
            dtype=torch.qint8, qscheme=torch.per_channel_symmetric
        ),
    )


def why_not(meta: Mapping[str, Any]) -> str | None:
    """Why a saved network gets no int8 copy, or None when it can have one."""
    recipe = meta["recipe"]
    backbone = recipe["backbone"]
    if meta["format"] != net.SAVED_FORMAT:
        return "it is an int8 copy already"
    if meta["task"] != "classification":
        return "an int8 copy of a number model is not judged yet"
    stacked = arch.parse(recipe.get("layers"), "layers") is not None
    if stacked or backbone in net.SCRATCH:
        what = "a layers stack" if stacked else backbone
        return f"{what} was trained from zero, and only a pretrained resnet gets an int8 copy"
    if backbone not in net.INT8_BACKBONES:
        return f"{backbone} has no static int8 form in torch's eager mode"
    return None


def _quantizable(
    torch: Any, backbone: str, outputs: int, head: Any, *, pretrained: bool = True
) -> Any:
    """`net._build` for an int8 copy: torchvision's quantizable twin adds only quant
    stubs that hold no weights, so a fit's state dict loads into it name for name."""
    if pretrained or head is not None:
        raise RecipeError("an int8 twin takes every weight from a saved network")
    if backbone not in net.INT8_BACKBONES:
        raise RecipeError(f"{backbone} has no quantizable twin")
    import torchvision.models.quantization as tvq

    model = getattr(tvq, backbone)(weights=None, progress=False, quantize=False)
    head_name = net.BACKBONES[backbone][1]
    features = model.get_submodule(head_name).in_features
    model.set_submodule(head_name, torch.nn.Linear(features, outputs))
    return model


def _prepared(
    torch: Any, recipe: Mapping[str, Any], outputs: int, state: Any = None
) -> tuple[Any, Any]:
    """The quantizable body with its observers in, and the fp32 head taken off it."""
    pick_engine(torch)
    body = net.model_for(torch, recipe, outputs, None, pretrained=False, build=_quantizable)
    if state is not None:
        body.load_state_dict(state)
    body.eval()
    head_name = net.BACKBONES[str(recipe["backbone"])][1]
    head = body.get_submodule(head_name)
    body.set_submodule(head_name, torch.nn.Identity())
    body.fuse_model(is_qat=False)
    body.qconfig = qconfig(torch)
    torch.ao.quantization.prepare(body, inplace=True)
    return body, head


def quantize(torch: Any, meta: Mapping[str, Any], state: Any, pixels: np.ndarray) -> Any:
    """The int8 copy of a saved fit() network: its fp32 weights loaded strictly, the head
    kept fp32, the body fused, observed on `pixels` (training images as `net.decode`
    gives them) in CPU batches of 32, and converted."""
    if (reason := why_not(meta)) is not None:
        raise RefusedError(reason)
    if not len(pixels):
        raise RefusedError("there is no training image to calibrate on")
    cpu = torch.device("cpu")
    with quiet():
        body, head = _prepared(torch, meta["recipe"], int(meta["outputs"]), state)
        with torch.no_grad():
            for start in range(0, len(pixels), CALIBRATION_BATCH):
                _stop_if_orphaned()
                body(net._to_device(torch, pixels[start : start + CALIBRATION_BATCH], cpu))
        torch.ao.quantization.convert(body, inplace=True)
    return int8_network(torch, body, head).eval()


def skeleton(torch: Any, meta: Mapping[str, Any]) -> Any:
    """What an int8 file's weights load into: the same modules, converted with nothing
    observed, so every number the network runs on comes from the file."""
    with quiet(uncalibrated=True):
        body, head = _prepared(torch, meta["recipe"], int(meta["outputs"]))
        torch.ao.quantization.convert(body, inplace=True)
    return int8_network(torch, body, head).eval()


def int8_network(torch: Any, body: Any, head: Any) -> Any:
    """The int8 body under its fp32 head, as one module: `head(body(images))`."""
    return _network_type(torch)(body, head)


@functools.cache
def _network_type(torch: Any) -> type[Any]:
    class Int8Network(torch.nn.Module):  # type: ignore[misc]
        def __init__(self, body: Any, head: Any) -> None:
            super().__init__()
            self.body = body
            self.head = head

        def forward(self, x: Any) -> Any:
            return self.head(self.body(x))

    return Int8Network


def int8_meta(
    torch: Any, meta: Mapping[str, Any], *, engine: str, source_sha256: str
) -> dict[str, Any]:
    """The format 2 metadata of the int8 copy of a network saved with `meta`."""
    return net.saved_meta(
        torch,
        meta["recipe"],
        task=str(meta["task"]),
        classes=list(meta["classes"] or []),
        outputs=int(meta["outputs"]),
        centre=float(meta["label_centre"]),
        spread=float(meta["label_spread"]),
        int8={"scheme": SCHEME, "engine": engine, "source_sha256": source_sha256},
    )


def save(torch: Any, network: Any, meta: Mapping[str, Any], path: Path) -> None:
    torch.save({net.SAVED_KEY: dict(meta), "state_dict": network.state_dict()}, path)


def fp32_beside(path: str | Path, sha256: str | None = None) -> str:
    """The fp32 file an int8 copy was made from, named only while it is still there: a
    copy <stem>.int8.pt is made beside <stem>.pt, or beside --output's <stem> of any
    suffix, and carries the sha256 of the file it was made from."""
    found = Path(path)
    if sha256 and found.name.endswith(_COPY_SUFFIX):
        stem = found.name.removesuffix(_COPY_SUFFIX)
        with contextlib.suppress(OSError):
            near = sorted(
                found.parent.glob(glob.escape(stem) + "*"),
                key=lambda p: (p.suffix != ".pt", p.name),
            )
            for candidate in near:
                if candidate.stem == stem and candidate.is_file() and _sha256(candidate) == sha256:
                    return str(candidate)
    return "the fp32 best_model.pt it was made from"


# ─── the child ───────────────────────────────────────────────────────────────


def main(argv: Sequence[str] | None = None) -> int:
    args = _arguments(argv)
    _PARENT[:] = [args.parent]
    try:
        return _main(args)
    finally:
        _PARENT.clear()


def _main(args: argparse.Namespace) -> int:
    out: Path = args.out
    try:
        _stop_if_orphaned()
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        return 1
    if not out.is_dir():
        # A run that has ended may have taken its temp folder away, and a child that made
        # it again would leave it behind.
        print(f"{out} is not there: the run that started this step makes it", file=sys.stderr)
        return 1
    status = _status()
    code = 1
    try:
        _make(args, status)
        code = 0
    except RefusedError as exc:
        status["reason"], code = str(exc), EXIT_REFUSED
    except Exception as exc:
        status["reason"] = f"{type(exc).__name__}: {exc}"
    finally:
        status["ok"] = code == 0
        if code:
            for name in (MODEL_FILE, FP32_FILE, INT8_FILE):
                (out / name).unlink(missing_ok=True)
            if status["reason"]:
                print(status["reason"], file=sys.stderr)
        _write_json(out / STATUS_FILE, status)
    return code


def _make(args: argparse.Namespace, status: dict[str, Any]) -> None:
    try:
        torch = net.torch_at_least()
    except ImportError as exc:
        raise RefusedError(_not_imported(exc)) from None
    except RuntimeError as exc:
        raise RefusedError(str(exc)) from None
    _stop_if_orphaned()
    status["torch"] = str(torch.__version__)
    if (missing := eager_int8_missing(torch)) is not None:
        raise RefusedError(f"this torch has no {missing}")
    model: Path = args.model
    fp32 = vision.load(model, device="cpu")
    meta = fp32.meta
    status["classes"] = list(meta["classes"] or [])
    status["bytes"]["fp32"] = model.stat().st_size
    if (reason := why_not(meta)) is not None:
        raise RefusedError(reason)
    status["engine"] = pick_engine(torch)
    torch.manual_seed(args.seed)
    calibration, unread = _decoded(_lines(args.calibration), int(meta["image_size"]))
    status["unreadable"]["calibration"] = len(unread)
    pixels = np.delete(calibration, unread, axis=0)
    del calibration
    if not len(pixels):
        raise RefusedError(
            f"none of the {len(unread)} calibration images could be read"
            if unread
            else "the calibration list names no image"
        )
    status["calibrated_on"] = len(pixels)
    tick = time.perf_counter()
    copy = quantize(torch, meta, fp32._network.state_dict(), pixels)
    status["seconds"]["calibrate"] = time.perf_counter() - tick
    del pixels
    path = args.out / MODEL_FILE
    made = int8_meta(torch, meta, engine=status["engine"], source_sha256=_sha256(model))
    save(torch, copy, made, path)
    del copy
    status["bytes"]["int8"] = path.stat().st_size
    int8 = vision.load(path, device="cpu")
    with quiet():
        both = _holdout(torch, fp32._network, int8._network, _lines(args.holdout), meta, status)
    np.save(args.out / FP32_FILE, both[0])
    np.save(args.out / INT8_FILE, both[1])
    status["seconds"] = {k: round(v, 3) for k, v in status["seconds"].items()}


def _holdout(
    torch: Any,
    fp32: Any,
    int8: Any,
    paths: Sequence[str],
    meta: Mapping[str, Any],
    status: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Both networks on every holdout image, in the list's order, from one decode."""
    cpu, size, task = torch.device("cpu"), int(meta["image_size"]), str(meta["task"])
    parts: dict[str, list[np.ndarray]] = {"fp32": [], "int8": []}
    unread = 0
    for start in range(0, len(paths), HOLDOUT_CHUNK):
        pixels, failed = _decoded(paths[start : start + HOLDOUT_CHUNK], size)
        unread += len(failed)
        for name, network in (("fp32", fp32), ("int8", int8)):
            tick = time.perf_counter()
            parts[name].append(_predicted(torch, network, pixels, cpu, task))
            status["seconds"][name] += time.perf_counter() - tick
    status["unreadable"]["holdout"] = unread
    width = int(meta["outputs"])

    def joined(name: str) -> np.ndarray:
        found = parts[name]
        return (
            np.concatenate(found).astype(np.float32) if found else np.zeros((0, width), np.float32)
        )

    return joined("fp32"), joined("int8")


def _predicted(torch: Any, network: Any, pixels: np.ndarray, cpu: Any, task: str) -> np.ndarray:
    parts = []
    for start in range(0, len(pixels), PREDICT_BATCH):
        _stop_if_orphaned()
        parts.append(net._predict(torch, network, pixels[start : start + PREDICT_BATCH], cpu, task))
    return np.concatenate(parts)


def _stop_if_orphaned() -> None:
    if _PARENT and os.getppid() != _PARENT[0]:
        raise RuntimeError("the run that started this int8 step has ended")


def _not_imported(exc: ImportError) -> str:
    """Why torch did not import: how to install it when it is not there, and the error
    itself when it is there and fails to load."""
    cause = exc.__cause__
    if cause is None or (isinstance(cause, ModuleNotFoundError) and cause.name == "torch"):
        return str(exc)
    return f"torch is installed but does not import: {type(cause).__name__}: {cause}"


def _decoded(paths: Sequence[str], size: int) -> tuple[np.ndarray, list[int]]:
    """`net.decode` over threads, and where the unreadable ones are: an image's bytes do
    not depend on the thread that read it."""
    chunks = [paths[i : i + DECODE_CHUNK] for i in range(0, len(paths), DECODE_CHUNK)]

    def one(chunk: Sequence[str]) -> tuple[np.ndarray, list[int]]:
        failed: list[int] = []
        return net.decode(chunk, size, failed=failed), failed

    with ThreadPoolExecutor(DECODE_THREADS) as pool:
        done = list(pool.map(one, chunks))
    if not done:
        return np.zeros((0, 3, size, size), np.uint8), []
    failed = [n * DECODE_CHUNK + i for n, (_, bad) in enumerate(done) for i in bad]
    return np.concatenate([pixels for pixels, _ in done]), failed


def _lines(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines()


def _sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _status() -> dict[str, Any]:
    return {
        "ok": False,
        "reason": None,
        "classes": [],
        "calibrated_on": 0,
        "unreadable": {"calibration": 0, "holdout": 0},
        "bytes": {"fp32": 0, "int8": 0},
        "engine": "",
        "scheme": SCHEME,
        "torch": "",
        "seconds": {"calibrate": 0.0, "fp32": 0.0, "int8": 0.0},
    }


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    part = path.with_name(f".{path.name}.part")
    part.write_text(json.dumps(payload), encoding="utf-8")
    os.replace(part, path)


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m iterate.targets.quant",
        description="Make the int8 copy of a fit() network and predict the holdout with both.",
    )
    parser.add_argument("--model", type=Path, required=True, help="the fp32 best_model.pt")
    parser.add_argument(
        "--calibration", type=Path, required=True, help="training image paths, one a line"
    )
    parser.add_argument(
        "--holdout", type=Path, required=True, help="holdout image paths, one a line, in order"
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="the folder to write into, made by the run"
    )
    parser.add_argument("--seed", type=int, required=True, help="the run's seed")
    parser.add_argument(
        "--parent",
        type=int,
        required=True,
        help="the process id of the run that started this step; it stops once that is gone",
    )
    return parser.parse_args(argv)


__all__ = [
    "EXIT_REFUSED",
    "SCHEME",
    "RefusedError",
    "eager_int8_missing",
    "fp32_beside",
    "int8_meta",
    "int8_network",
    "main",
    "pick_engine",
    "qconfig",
    "quantize",
    "quiet",
    "save",
    "skeleton",
    "why_not",
]


if __name__ == "__main__":
    # Run with -m, this file is __main__, and a load imports it again by its own name.
    # The entry runs from that copy, so both raise and catch the one RefusedError.
    from iterate.targets.quant import main as entry

    sys.exit(entry())
