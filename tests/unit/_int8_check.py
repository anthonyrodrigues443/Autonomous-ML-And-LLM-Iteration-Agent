"""The int8 copy under real torch, each check run in a child by test_int8_torch.

Like `_vision_load_check`, this module stands in for a user's app and for the child the
host runs, so it imports numpy, PIL, `iterate.vision` and the two light network modules,
and never pandas, scikit-learn or the agent. Random weights, 32 and 64 px, at most 16
images a step. Each check prints one JSON line.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import socket
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from iterate.targets import net, quant
from iterate.vision import load

HEAVY = ("pandas", "sklearn", "lightgbm", "scipy", "iterate.targets.dl", "iterate.core", "openai")
CLASSES = ["cat", "dog", "emu"]
CALIBRATION = 16
CONTRACT = {
    "ok",
    "reason",
    "classes",
    "calibrated_on",
    "unreadable",
    "bytes",
    "engine",
    "scheme",
    "torch",
    "seconds",
}


def _recipe(backbone: str, size: int, **extra: Any) -> dict[str, Any]:
    return {
        "backbone": backbone,
        "unfreeze": "all",
        "epochs": 1,
        "image_size": size,
        "layers": None,
        "head": None,
        "drop_stages": 0,
        **extra,
    }


def _fp32_file(torch: Any, path: Path, recipe: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    """A best_model.pt the way a run saves one, from random weights."""
    torch.manual_seed(0)
    outputs = len(CLASSES)
    model = net.model_for(torch, recipe, outputs, None, pretrained=False).eval()
    meta = net.saved_meta(torch, recipe, task="classification", classes=CLASSES, outputs=outputs)
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save({net.SAVED_KEY: meta, "state_dict": state}, path)
    return model, {net.SAVED_KEY: meta, "state_dict": state}


def _pixels(count: int, size: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, (count, 3, size, size), dtype=np.uint8)


def _images(folder: Path, count: int) -> list[Path]:
    """Images that differ from each other, so outputs in the wrong order would show."""
    rng = np.random.default_rng(3)
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for i in range(count):
        shape = (30 + 5 * i, 70 - 4 * i, 3)
        tint = np.array([180 * (i % 3 == c) for c in range(3)])
        pixels = (rng.integers(0, 70, shape) + tint).astype(np.uint8)
        paths.append(folder / f"{i}.png")
        Image.fromarray(pixels).save(paths[-1])
    return paths


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _int8_file(torch: Any, root: Path, recipe: dict[str, Any]) -> tuple[Any, Any, Path, Path]:
    fp32_path, path = root / "best_model.pt", root / "best_model.int8.pt"
    fp32, saved = _fp32_file(torch, fp32_path, recipe)
    meta = saved[net.SAVED_KEY]
    calibration = _pixels(CALIBRATION, int(recipe["image_size"]), seed=1)
    copy = quant.quantize(torch, meta, saved["state_dict"], calibration)
    engine = quant.pick_engine(torch)
    made = quant.int8_meta(torch, meta, engine=engine, source_sha256=_sha256(fp32_path))
    quant.save(torch, copy, made, path)
    return fp32, copy, fp32_path, path


def _probabilities(torch: Any, network: Any, pixels: np.ndarray) -> np.ndarray:
    return net._predict(torch, network, pixels, torch.device("cpu"), "classification")


def _convs(network: Any, *, quantized: bool) -> int:
    return sum(
        type(m).__name__ in ("Conv2d", "ConvReLU2d")
        and ("quantized" in type(m).__module__) == quantized
        for m in network.modules()
    )


def _round_trip(torch: Any, root: Path, recipe: dict[str, Any]) -> dict[str, Any]:
    fp32, copy, fp32_path, path = _int8_file(torch, root, recipe)
    images = _images(root / "images", 4)
    pixels = net.pixels_of(images, int(recipe["image_size"]))
    expected = _probabilities(torch, copy, pixels)
    with quant.quiet():
        opened = torch.load(path, map_location="cpu", weights_only=True)
        rebuilt = quant.skeleton(torch, opened[net.SAVED_KEY])
        rebuilt.load_state_dict(opened["state_dict"])
    model = load(path, device="cpu")
    try:
        load(path, device="mps")
        refused = ""
    except ValueError as exc:
        refused = str(exc).replace(str(root), "<tmp>")
    x = net._to_device(torch, pixels, torch.device("cpu"))
    with torch.no_grad():
        logits32, logits8 = fp32(x), copy(x)
    meta = opened[net.SAVED_KEY]
    return {
        "names": model.predict(images),
        "expected": [CLASSES[i] for i in expected.argmax(1)],
        "load_same": bool(np.array_equal(model.predict_proba(images), expected)),
        "skeleton_same": bool(np.array_equal(_probabilities(torch, rebuilt, pixels), expected)),
        "logit_error": float((logits8 - logits32).norm() / logits32.norm()),
        "share_of_fp32": path.stat().st_size / fp32_path.stat().st_size,
        "format": meta["format"],
        "precision": meta["precision"],
        "quantization": meta["quantization"],
        "source_is_fp32_file": meta["quantization"]["source_sha256"] == _sha256(fp32_path),
        "recipe_kept": meta["recipe"] == recipe,
        "int8_convs": _convs(copy.body, quantized=True),
        "fp32_convs": _convs(copy.body, quantized=False),
        "head": type(copy.head).__name__,
        "head_layers": [type(m).__name__ for m in copy.head.modules()][1:],
        "repr": repr(model),
        "device": model.device,
        "refused": refused,
    }


def round_trips(backbone: str) -> dict[str, Any]:
    torch = net.torch_at_least()
    out: dict[str, Any] = {}
    for size in (32, 64):
        with tempfile.TemporaryDirectory() as tmp:
            out[str(size)] = _round_trip(torch, Path(tmp), _recipe(backbone, size))
    return out


def dropped_stage_and_head() -> dict[str, Any]:
    torch = net.torch_at_least()
    recipe = _recipe("resnet18", 32, drop_stages=1, head=[["linear", 16], ["dropout", 0.2]])
    with tempfile.TemporaryDirectory() as tmp:
        result = _round_trip(torch, Path(tmp), recipe)
    return result


def engines() -> dict[str, Any]:
    """The engine torch starts on becomes the platform's, and one set by hand, other than
    onednn on a Mac, is kept by `pick_engine`, by a quantize and by a load. torch sets
    'none' only where it lists it: a Mac starts on 'none', or on onednn from torch 2.16,
    and will not go back to 'none', so this reads the engine first, and a torch built with
    fbgemm starts on x86 and may never take 'none'."""
    torch = net.torch_at_least()
    quantized = torch.backends.quantized
    start = quantized.engine
    if start != "none" and "none" in quantized.supported_engines:
        quantized.engine = "none"
    reset = quantized.engine
    chosen = quant.pick_engine(torch)
    supported = [e for e in quantized.supported_engines if e != "none"]
    not_by_hand = {chosen, "onednn"} if platform.system() == "Darwin" else {chosen}
    others = [e for e in ("fbgemm", "x86", "onednn", "qnnpack") if e in {*supported} - not_by_hand]
    by_hand = others[0] if others else chosen
    quantized.engine = by_hand
    picked = quant.pick_engine(torch)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _int8_file(torch, root, _recipe("resnet18", 32))
        after_quantize = quantized.engine
        images = _images(root / "images", 3)
        names = load(root / "best_model.int8.pt", device="cpu").predict(images)
        after_load = quantized.engine
    return {
        "machine": platform.machine().lower(),
        "system": platform.system(),
        "supported": supported,
        "start": start,
        "reset": reset,
        "chosen": chosen,
        "by_hand": by_hand,
        "picked": picked,
        "after_quantize": after_quantize,
        "after_load": after_load,
        "names": names,
    }


def _lists(root: Path, images: list[Path]) -> tuple[Path, Path, list[str]]:
    """Five readable training images and one that is not; six readable holdout images,
    one path to no file and one file that is not an image, in that order."""
    broken = root / "broken"
    broken.write_bytes(b"not an image")
    calibration = [*map(str, images[:5]), str(broken)]
    holdout = [*map(str, images[2:]), str(root / "gone"), str(broken)]
    (root / "calibration.txt").write_text("\n".join(calibration) + "\n")
    (root / "holdout.txt").write_text("\n".join(holdout) + "\n")
    return root / "calibration.txt", root / "holdout.txt", holdout


def _child(
    model: Path, root: Path, out: Path, env: dict[str, str]
) -> subprocess.CompletedProcess[str]:
    out.mkdir()
    command = [
        sys.executable,
        "-m",
        "iterate.targets.quant",
        "--model",
        str(model),
        "--calibration",
        str(root / "calibration.txt"),
        "--holdout",
        str(root / "holdout.txt"),
        "--out",
        str(out),
        "--seed",
        "7",
        "--parent",
        str(os.getpid()),
    ]
    return subprocess.run(command, capture_output=True, text=True, timeout=600, env=env)


def child_entry() -> dict[str, Any]:
    torch = net.torch_at_least()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        hub = root / "torch-home"
        hub.mkdir()
        env = {**os.environ, "TORCH_HOME": str(hub)}
        fp32, _ = _fp32_file(torch, root / "best_model.pt", _recipe("resnet18", 32))
        images = _images(root / "images", 8)
        _, _, holdout = _lists(root, images)
        ran = _child(root / "best_model.pt", root, root / "out", env)
        out = root / "out"
        status = json.loads((out / quant.STATUS_FILE).read_text())
        fp32_rows, int8_rows = np.load(out / quant.FP32_FILE), np.load(out / quant.INT8_FILE)
        pixels = net.decode(holdout, 32)
        expected32 = _probabilities(torch, fp32, pixels)
        reopened = load(out / quant.MODEL_FILE, device="cpu")
        expected8 = _probabilities(torch, reopened._network, pixels)

        dialled: list[Any] = []

        def refuse(self: Any, address: Any) -> None:
            dialled.append(address)
            raise OSError("no network in this check")

        socket.socket.connect = refuse  # type: ignore[method-assign]
        (root / "again").mkdir()
        in_process = quant.main(
            [
                "--model",
                str(root / "best_model.pt"),
                "--calibration",
                str(root / "calibration.txt"),
                "--holdout",
                str(root / "holdout.txt"),
                "--out",
                str(root / "again"),
                "--seed",
                "7",
                "--parent",
                str(os.getppid()),
            ]
        )
        same_again = np.array_equal(np.load(root / "again" / quant.INT8_FILE), int8_rows)

        _fp32_file(torch, root / "scratch.pt", _recipe("simple_cnn", 32))
        refused = _child(root / "scratch.pt", root, root / "refused", env)
        (root / "text.pt").write_text("not a network")
        failed = _child(root / "text.pt", root, root / "failed", env)
        return {
            "returncode": ran.returncode,
            "stderr": ran.stderr[-1500:],
            "files": sorted(p.name for p in out.iterdir()),
            "keys": sorted(status),
            "contract": sorted(CONTRACT),
            "status": status,
            "shapes": [list(fp32_rows.shape), list(int8_rows.shape)],
            "dtypes": [str(fp32_rows.dtype), str(int8_rows.dtype)],
            "fp32_gap": float(np.abs(fp32_rows - expected32).max()),
            "int8_gap": float(np.abs(int8_rows - expected8).max()),
            "rows_differ": bool(np.ptp(fp32_rows[:6], axis=0).max() > 1e-4),
            "blank_rows_equal": bool(np.array_equal(fp32_rows[6], fp32_rows[7])),
            "fp32_bytes": (root / "best_model.pt").stat().st_size,
            "int8_bytes": (out / quant.MODEL_FILE).stat().st_size,
            "meta_engine": reopened.meta["quantization"]["engine"],
            "downloaded": sorted(p.name for p in hub.rglob("*")),
            "in_process": in_process,
            "dialled": [str(a) for a in dialled],
            "same_again": same_again,
            "refused": {
                "returncode": refused.returncode,
                "status": json.loads((root / "refused" / quant.STATUS_FILE).read_text()),
                "files": sorted(p.name for p in (root / "refused").iterdir()),
            },
            "failed": {
                "returncode": failed.returncode,
                "stderr": failed.stderr[-1500:],
                "status": json.loads((root / "failed" / quant.STATUS_FILE).read_text()),
                "files": sorted(p.name for p in (root / "failed").iterdir()),
            },
        }


_LOADER = """
import json, sys, warnings
import torch
from iterate.vision import load
before = torch.backends.quantized.engine
with warnings.catch_warnings(record=True) as seen:
    warnings.simplefilter("always")
    model = load(sys.argv[1])
    names = model.predict(sys.argv[2:])
heavy = [m for m in {heavy!r} if m in sys.modules]
print(json.dumps({{
    "names": names,
    "heavy": heavy,
    "repr": repr(model),
    "before": before,
    "after": torch.backends.quantized.engine,
    "warned": [str(w.message)[:120] for w in seen],
}}))
"""


def int8_load_is_light() -> dict[str, Any]:
    """The load runs in a fresh interpreter, which is the user's app, and which has not
    set an int8 engine yet."""
    torch = net.torch_at_least()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _int8_file(torch, root, _recipe("resnet18", 32))
        images = [str(p) for p in _images(root / "images", 3)]
        script = _LOADER.format(heavy=HEAVY)
        ran = subprocess.run(
            [sys.executable, "-c", script, str(root / "best_model.int8.pt"), *images],
            capture_output=True,
            text=True,
            timeout=300,
        )
        if ran.returncode:
            return {"error": ran.stderr[-1500:]}
        result: dict[str, Any] = json.loads(ran.stdout.strip().splitlines()[-1])
        result["here"] = [m for m in HEAVY if m in sys.modules]
        return result


CHECKS = {
    f.__name__: f
    for f in (round_trips, dropped_stage_and_head, engines, child_entry, int8_load_is_light)
}


if __name__ == "__main__":
    print(json.dumps(CHECKS[sys.argv[1]](*sys.argv[2:])))
