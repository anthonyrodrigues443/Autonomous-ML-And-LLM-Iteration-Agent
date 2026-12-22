"""The int8 copy of a fit() winner: the torch side.

The first half needs no torch: the decode the child shares between its two holdout
passes, the engine rule, the pinned scheme, which networks get a copy and what a refused
child writes. The second half runs real torch in child processes (torch never loads in
the pytest process) and is skipped where torch is absent, unless ITERATE_INT8_CHECKS is
"required": CI's int8-x86 job sets it, so a torch that failed to install fails there
instead of passing as skips. That job is the only place these checks meet x86's engine.
"""

from __future__ import annotations

import functools
import hashlib
import importlib.util
import json
import os
import platform
import signal
import subprocess
import sys
import time
import warnings
from types import ModuleType, SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from PIL import Image

from evals.config import REPO_ROOT
from iterate.targets import dl, net, quant

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.unit

CLASSES = ["cat", "dog", "emu"]
CONTRACT = [
    "bytes",
    "calibrated_on",
    "classes",
    "engine",
    "ok",
    "reason",
    "scheme",
    "seconds",
    "torch",
    "unreadable",
]


# ─── no torch needed ─────────────────────────────────────────────────────────


def _pictures(folder: Path) -> tuple[list[str], list[int]]:
    """Every kind of file a holdout can hold, and where the ones a fit leaves blank are."""
    rng = np.random.default_rng(11)

    def noise(height: int, width: int) -> np.ndarray:
        return rng.integers(0, 256, (height, width, 3), dtype=np.uint8)

    ramp = np.tile(np.linspace(0.0, 1.0, 61), (47, 1))
    Image.fromarray(noise(37, 211)).save(folder / "wide.png")
    Image.fromarray(noise(203, 41)).save(folder / "tall.png")
    Image.fromarray(noise(9, 13)).save(folder / "tiny.png")
    Image.fromarray((ramp * 65535).astype(np.uint16)).save(folder / "sixteen.png")
    Image.fromarray(ramp.astype(np.float32)).save(folder / "float.tiff")
    Image.fromarray(noise(30, 40)).convert("L").save(folder / "grey.png")
    Image.fromarray(noise(30, 40)).convert("P").save(folder / "palette.png")
    Image.fromarray(rng.integers(0, 256, (30, 40, 4), dtype=np.uint8)).save(folder / "alpha.png")
    Image.fromarray(noise(2, 200)).save(folder / "sliver.png")
    Image.fromarray(noise(48, 48)).save(folder / "cut.jpg")
    (folder / "cut.jpg").write_bytes((folder / "cut.jpg").read_bytes()[:200])
    (folder / "text.png").write_text("not an image")
    (folder / "folder").mkdir()
    names = [
        "wide.png",
        "tall.png",
        "tiny.png",
        "sixteen.png",
        "float.tiff",
        "grey.png",
        "palette.png",
        "alpha.png",
        "sliver.png",
        "cut.jpg",
        "text.png",
        "gone.png",
        "folder",
    ]
    return [str(folder / name) for name in names] + [""], [9, 10, 11, 12, 13]


def test_the_childs_decode_is_the_fits_decode_byte_for_byte(tmp_path: Path) -> None:
    """The recorded score came from the fit's decode, which leaves a missing or unreadable
    image blank and reads a sliver like any other picture. The child imports that one
    decode from `net`, so its holdout pixels are the fit's."""
    assert dl.decode is net.decode
    paths, blank = _pictures(tmp_path)
    failed: list[int] = []
    pixels = net.decode(paths, 32, failed=failed)
    assert np.array_equal(pixels, dl.decode(paths, 32))
    assert failed == blank
    assert not pixels[blank].any()
    assert pixels[[i for i in range(len(paths)) if i not in blank]].any(axis=(1, 2, 3)).all()
    assert np.array_equal(net.decode(paths, 32), pixels)


def test_an_image_over_the_pixel_limit_is_blank_in_both_decodes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    Image.new("RGB", (64, 64), (200, 10, 10)).save(tmp_path / "big.png")
    Image.new("RGB", (9, 9), (10, 200, 10)).save(tmp_path / "small.png")
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 100)
    paths = [str(tmp_path / "big.png"), str(tmp_path / "small.png")]
    failed: list[int] = []
    # Pillow checks a crop against the limit too, so the square stays under it.
    pixels = net.decode(paths, 8, failed=failed)
    assert np.array_equal(pixels, dl.decode(paths, 8))
    assert failed == [0]
    assert not pixels[0].any()
    assert pixels[1].any()


def test_the_child_decodes_on_threads_to_the_same_bytes_in_the_same_rows(tmp_path: Path) -> None:
    paths, _ = _pictures(tmp_path)
    many = [paths[i % len(paths)] for i in range(3 * quant.DECODE_CHUNK + 5)]
    expected_failed: list[int] = []
    expected = net.decode(many, 16, failed=expected_failed)
    pixels, failed = quant._decoded(many, 16)
    assert np.array_equal(pixels, expected)
    assert failed == expected_failed
    assert quant._decoded([], 16)[0].shape == (0, 3, 16, 16)


def _engines(engine: str, supported: list[str]) -> SimpleNamespace:
    quantized = SimpleNamespace(engine=engine, supported_engines=supported)
    return SimpleNamespace(backends=SimpleNamespace(quantized=quantized))


@pytest.mark.parametrize(
    ("machine", "engine", "supported", "expected"),
    [
        ("arm64", "none", ["qnnpack"], "qnnpack"),
        ("aarch64", "none", ["qnnpack", "none"], "qnnpack"),
        ("x86_64", "none", ["qnnpack", "none", "onednn", "x86", "fbgemm"], "x86"),
        ("AMD64", "none", ["none", "fbgemm", "qnnpack"], "fbgemm"),
        ("arm64", "fbgemm", ["qnnpack", "fbgemm"], "fbgemm"),
        ("x86_64", "qnnpack", ["qnnpack", "x86", "fbgemm"], "qnnpack"),
    ],
)
def test_an_engine_of_none_becomes_the_platforms_and_one_already_set_is_kept(
    monkeypatch: pytest.MonkeyPatch, machine: str, engine: str, supported: list[str], expected: str
) -> None:
    monkeypatch.setattr(platform, "machine", lambda: machine)
    torch = _engines(engine, supported)
    assert quant.pick_engine(torch) == expected
    assert torch.backends.quantized.engine == expected


@pytest.mark.parametrize(
    ("system", "supported", "expected"),
    [
        ("Darwin", ["qnnpack", "onednn"], "qnnpack"),
        ("Darwin", ["onednn"], "onednn"),
        ("Linux", ["qnnpack", "onednn"], "onednn"),
    ],
)
def test_the_onednn_that_torch_starts_a_mac_on_gives_way_to_qnnpack(
    monkeypatch: pytest.MonkeyPatch, system: str, supported: list[str], expected: str
) -> None:
    monkeypatch.setattr(platform, "system", lambda: system)
    monkeypatch.setattr(platform, "machine", lambda: "arm64")
    torch = _engines("onednn", supported)
    assert quant.pick_engine(torch) == expected
    assert torch.backends.quantized.engine == expected


def test_a_torch_with_no_int8_engine_is_refused_in_plain_words(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(platform, "machine", lambda: "x86_64")
    with pytest.raises(quant.RefusedError, match=r"this torch has no int8 engine"):
        quant.pick_engine(_engines("none", ["none"]))


def test_the_scheme_is_pinned_and_never_torchs_default_of_the_day() -> None:
    class Observer:
        def __init__(self, name: str) -> None:
            self.name = name

        def with_args(self, **kwargs: Any) -> tuple[str, dict[str, Any]]:
            return self.name, kwargs

    def default(*args: Any) -> None:
        pytest.fail("the scheme must not come from get_default_qconfig")

    tq = SimpleNamespace(
        QConfig=lambda **kwargs: kwargs,
        HistogramObserver=Observer("histogram"),
        PerChannelMinMaxObserver=Observer("per channel min max"),
        get_default_qconfig=default,
    )
    fake = SimpleNamespace(
        ao=SimpleNamespace(quantization=tq),
        quint8="quint8",
        qint8="qint8",
        per_tensor_affine="per_tensor_affine",
        per_channel_symmetric="per_channel_symmetric",
    )
    assert quant.qconfig(fake) == {
        "activation": (
            "histogram",
            {"dtype": "quint8", "qscheme": "per_tensor_affine", "quant_min": 0, "quant_max": 127},
        ),
        "weight": ("per channel min max", {"dtype": "qint8", "qscheme": "per_channel_symmetric"}),
    }


def _meta(
    backbone: str = "resnet18", task: str = "classification", **recipe: Any
) -> dict[str, Any]:
    plan = {"backbone": backbone, "image_size": 64, "layers": None, "head": None, **recipe}
    classes = [] if task == "regression" else CLASSES
    torch = SimpleNamespace(__version__="2.14.0")
    return net.saved_meta(torch, plan, task=task, classes=classes, outputs=len(classes) or 1)


@pytest.mark.parametrize(
    ("meta", "said"),
    [
        (_meta(), None),
        (_meta("resnet50", drop_stages=2, head=[["linear", 64], ["dropout", 0.2]]), None),
        (_meta("convnext_tiny"), "convnext_tiny has no static int8 form in torch's eager mode"),
        (_meta("simple_cnn"), "simple_cnn was trained from zero, and only a pretrained resnet"),
        (_meta("layers_net", layers=[["conv", 16], ["pool"]]), "a layers stack was trained from"),
        (_meta(task="regression"), "an int8 copy of a number model is not judged yet"),
        ({**_meta(), "format": 2}, "it is an int8 copy already"),
    ],
)
def test_only_a_pretrained_resnet_classifier_gets_an_int8_copy(
    meta: dict[str, Any], said: str | None
) -> None:
    found = quant.why_not(meta)
    if said is None:
        assert found is None
    else:
        assert found is not None
        assert found.startswith(said)


def _weights(path: Path, data: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


@pytest.mark.parametrize(
    "fp32", ["runs/r1/best_model.pt", "out/pets.pt", "out/pets.pth", "out/pets"]
)
def test_a_refusal_names_the_fp32_file_the_copy_was_made_from_while_it_is_there(
    tmp_path: Path, fp32: str
) -> None:
    """--output names the fp32 file with any suffix or none, and the copy beside it is
    always <stem>.int8.pt."""
    source = tmp_path / fp32
    made = _weights(source, b"the network the copy was made from")
    _weights(source.with_name(source.stem + ".csv"), b"predictions under the same stem")
    copy = source.with_name(source.stem + ".int8.pt")
    assert quant.fp32_beside(copy, made) == str(source)
    assert quant.fp32_beside(copy, "ab" * 32) == "the fp32 best_model.pt it was made from"
    source.unlink()
    assert quant.fp32_beside(copy, made) == "the fp32 best_model.pt it was made from"
    assert quant.fp32_beside(tmp_path / "renamed.pt", made) == (
        "the fp32 best_model.pt it was made from"
    )


_OBSERVER = "must run observer before calling calculate_qparams."
_SAID: list[tuple[str, type[Warning]]] = [
    ("torch.ao.quantization is deprecated and will be removed in 2.10.", DeprecationWarning),
    ("TypedStorage is deprecated. It will be removed in the future", UserWarning),
    (
        "torch.quantize_per_tensor, torch.quantize_per_channel and other quantized tensor "
        "creation functions that produce tensors with dtype torch.quint8 are deprecated",
        UserWarning,
    ),
    (_OBSERVER, UserWarning),
    ("some other deprecation", DeprecationWarning),
    ("torch.ao.quantization is deprecated", UserWarning),
]


def test_quiet_hides_torchs_int8_notices_by_name_and_nothing_else() -> None:
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        with quant.quiet():
            for message, category in _SAID:
                warnings.warn(message, category, stacklevel=1)
        with quant.quiet(uncalibrated=True):
            warnings.warn(_OBSERVER, UserWarning, stacklevel=1)
    assert [str(w.message) for w in seen] == [
        _OBSERVER,
        "some other deprecation",
        "torch.ao.quantization is deprecated",
    ]


def _child_args(tmp_path: Path, parent: int | None = None) -> list[str]:
    """A child's arguments, its folder made as the run makes it. `parent` is the run's
    process id: this process's own parent when `main` runs in it."""
    for name in ("best_model.pt", "calibration.txt", "holdout.txt"):
        (tmp_path / name).write_text("")
    (tmp_path / "out").mkdir(exist_ok=True)
    return [
        "--model",
        str(tmp_path / "best_model.pt"),
        "--calibration",
        str(tmp_path / "calibration.txt"),
        "--holdout",
        str(tmp_path / "holdout.txt"),
        "--out",
        str(tmp_path / "out"),
        "--seed",
        "42",
        "--parent",
        str(os.getppid() if parent is None else parent),
    ]


@pytest.mark.parametrize(
    ("torch", "said"),
    [
        (None, "opening a saved network needs torch and torchvision: pip install"),
        ("2.9.0", "this torch has no eager int8 quantization (torch.ao.quantization)"),
        ("2.5.1", "opening a saved network needs torch 2.6 or newer"),
    ],
)
def test_a_refused_child_exits_3_and_still_writes_the_whole_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, torch: str | None, said: str
) -> None:
    fake = None
    if torch is not None:
        fake = ModuleType("torch")
        fake.__version__ = torch  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake)
    assert quant.main(_child_args(tmp_path)) == quant.EXIT_REFUSED
    assert quant._PARENT == []
    out = tmp_path / "out"
    assert sorted(p.name for p in out.iterdir()) == ["status.json"]
    status = json.loads((out / "status.json").read_text())
    assert sorted(status) == CONTRACT
    assert status["ok"] is False
    assert status["reason"].startswith(said)
    assert status["scheme"] == net.INT8_SCHEME
    assert status["unreadable"] == {"calibration": 0, "holdout": 0}
    assert status["seconds"] == {"calibrate": 0.0, "fp32": 0.0, "int8": 0.0}


def test_the_child_module_imports_no_torch_and_none_of_the_agent() -> None:
    script = (
        "import sys; import iterate.targets.quant; "
        "print([m for m in ('torch', 'pandas', 'sklearn', 'lightgbm', 'iterate.targets.dl', "
        "'iterate.core') if m in sys.modules])"
    )
    out = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True, timeout=120
    )
    assert out.stdout.strip() == "[]"
    usage = subprocess.run(
        [sys.executable, "-m", "iterate.targets.quant", "--help"],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert usage.returncode == 0
    for flag in ("--model", "--calibration", "--holdout", "--out", "--seed", "--parent"):
        assert flag in usage.stdout


def test_a_child_whose_folder_is_gone_writes_nothing_and_makes_no_folder(tmp_path: Path) -> None:
    """A run that has ended may have taken its temp folder away; a child that made the
    folder again would leave it behind."""
    args = _child_args(tmp_path)
    (tmp_path / "out").rmdir()
    assert quant.main(args) == 1
    assert not (tmp_path / "out").exists()
    assert quant._PARENT == []


def test_a_torch_that_is_there_but_will_not_import_says_why_and_not_how_to_install(
    tmp_path: Path,
) -> None:
    """The run has found torch installed before it starts the child, so a torch that
    then fails to load is reported by its own error."""
    fake = tmp_path / "fake" / "torch"
    fake.mkdir(parents=True)
    failure = "dlopen(libtorch_cpu.dylib, 0x000A): Library not loaded: @rpath/libomp.dylib"
    (fake / "__init__.py").write_text(f"raise ImportError({failure!r})\n", encoding="utf-8")
    paths = [str(tmp_path / "fake"), *filter(None, [os.environ.get("PYTHONPATH")])]
    ran = subprocess.run(
        [sys.executable, "-P", "-m", "iterate.targets.quant", *_child_args(tmp_path, os.getpid())],
        capture_output=True,
        text=True,
        timeout=120,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(paths)},
    )
    assert ran.returncode == quant.EXIT_REFUSED, ran.stderr[-1500:]
    status = json.loads((tmp_path / "out" / "status.json").read_text())
    assert status["reason"] == f"torch is installed but does not import: ImportError: {failure}"


_GONE_BEFORE_THE_CHILD_RUNS = """
import os, subprocess, sys
from pathlib import Path

root = Path(sys.argv[1])
late = (
    "import runpy, sys, time; time.sleep(1); sys.argv[0] = 'quant'; "
    "runpy.run_module('iterate.targets.quant', run_name='__main__')"
)
argv = [sys.executable, "-P", "-c", late, *sys.argv[2:], "--parent", str(os.getpid())]
with (root / "child.log").open("wb") as log:
    proc = subprocess.Popen(
        argv, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, process_group=0
    )
(root / "child.pid").write_text(str(proc.pid))
os._exit(0)
"""


def _running(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def test_a_child_whose_run_died_before_its_code_ran_stops_at_its_start(tmp_path: Path) -> None:
    """The run passes its own process id, so a child whose run was killed before the
    child's code ran, and which was handed to another parent then, still sees the run is
    gone, and makes nothing. The child here waits a second before its code runs."""
    host = tmp_path / "host.py"
    host.write_text(_GONE_BEFORE_THE_CHILD_RUNS, encoding="utf-8")
    args = _child_args(tmp_path)[:-2]
    subprocess.run([sys.executable, str(host), str(tmp_path), *args], check=True, timeout=60)
    pid = int((tmp_path / "child.pid").read_text())
    log = tmp_path / "child.log"
    ended = "the run that started this int8 step has ended"

    def said() -> str:
        return log.read_text(errors="replace")

    try:
        # Its new parent may leave it a zombie for a while, so its last line is waited on.
        until = time.monotonic() + 60
        while time.monotonic() < until and _running(pid) and ended not in said():
            time.sleep(0.1)
        time.sleep(0.5)
    finally:
        if _running(pid) and ended not in said():
            os.kill(pid, signal.SIGKILL)
    assert ended in said()
    assert list((tmp_path / "out").iterdir()) == []


def test_a_child_whose_run_has_ended_stops_itself_between_batches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A run that quits through os._exit, or is killed, cannot stop its child, which
    would otherwise run on to the end of the holdout."""
    monkeypatch.setattr(quant, "_PARENT", [])
    quant._stop_if_orphaned()
    monkeypatch.setattr(quant, "_PARENT", [os.getppid()])
    quant._stop_if_orphaned()
    monkeypatch.setattr(quant, "_PARENT", [os.getppid() + 1])
    with pytest.raises(RuntimeError, match="the run that started this int8 step has ended"):
        quant._stop_if_orphaned()
    asked: list[int] = []
    monkeypatch.setattr(net, "_predict", lambda torch, network, pixels, *a: asked.append(1))
    with pytest.raises(RuntimeError):
        quant._predicted(None, None, np.zeros((70, 3, 8, 8), np.uint8), None, "classification")
    assert asked == []


# ─── real torch, in a child process ──────────────────────────────────────────

needs_torch = pytest.mark.skipif(
    importlib.util.find_spec("torch") is None
    and os.environ.get("ITERATE_INT8_CHECKS") != "required",
    reason="torch is not installed",
)


@functools.cache
def _check(name: str, *args: str) -> dict[str, Any]:
    out = subprocess.run(
        [sys.executable, "-m", "tests.unit._int8_check", name, *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert out.returncode == 0, out.stderr[-1500:]
    result: dict[str, Any] = json.loads(out.stdout.strip().splitlines()[-1])
    return result


def test_torch_never_loads_in_the_test_process() -> None:
    assert "torch" not in sys.modules


@needs_torch
@pytest.mark.parametrize("size", ["32", "64"])
@pytest.mark.parametrize("backbone", ["resnet18", "resnet50"])
def test_a_resnet_winner_quantizes_saves_and_reopens_through_load(backbone: str, size: str) -> None:
    found = _check("round_trips", backbone)[size]
    assert found["names"] == found["expected"]
    assert set(found["names"]) <= set(CLASSES)
    assert found["load_same"]
    assert found["repr"] == f"SavedModel({backbone}, 3 classes, {size} px, int8, on cpu)"
    assert found["device"] == "cpu"
    assert (found["format"], found["precision"]) == (net.INT8_FORMAT, "int8")
    assert found["quantization"]["scheme"] == net.INT8_SCHEME
    assert found["quantization"]["engine"] in net.INT8_ENGINES
    assert found["source_is_fp32_file"]
    assert found["recipe_kept"]
    assert found["int8_convs"] > 0
    assert found["fp32_convs"] == 0
    assert found["head"] == "Linear"
    # Random weights say nothing of accuracy; this only catches a scheme that broke.
    assert found["logit_error"] < 0.25


@needs_torch
@pytest.mark.parametrize("backbone", ["resnet18", "resnet50"])
def test_the_int8_file_is_under_30_percent_of_fp32s(backbone: str) -> None:
    found = _check("round_trips", backbone)
    assert [found[size]["share_of_fp32"] < 0.30 for size in ("32", "64")] == [True, True]


@needs_torch
@pytest.mark.parametrize("backbone", ["resnet18", "resnet50"])
def test_an_uncalibrated_skeleton_reloads_to_the_calibrated_models_exact_outputs(
    backbone: str,
) -> None:
    found = _check("round_trips", backbone)
    assert [found[size]["skeleton_same"] for size in ("32", "64")] == [True, True]


@needs_torch
def test_a_dropped_stage_and_a_custom_head_quantize_and_reload_to_identical_outputs() -> None:
    found = _check("dropped_stage_and_head")
    assert found["load_same"]
    assert found["skeleton_same"]
    assert found["names"] == found["expected"]
    assert found["recipe_kept"]
    assert found["head"] == "Sequential"
    assert found["head_layers"] == ["Linear", "ReLU", "Dropout", "Linear"]
    # resnet18 has 20 convolutions and layer4 holds 5 of them.
    assert (found["int8_convs"], found["fp32_convs"]) == (15, 0)
    assert found["logit_error"] < 0.25


@needs_torch
def test_load_refuses_the_gpu_for_an_int8_file_in_plain_words() -> None:
    assert _check("round_trips", "resnet18")["32"]["refused"] == (
        "<tmp>/best_model.int8.pt is an int8 copy, which runs on the CPU only: load it with "
        "device='cpu', or load <tmp>/best_model.pt to run on mps"
    )


@needs_torch
def test_the_engine_torch_starts_on_becomes_the_platforms_and_one_set_by_hand_is_kept() -> None:
    found = _check("engines")
    started_on = ("none", "onednn") if found["system"] == "Darwin" else ("none",)
    if found["reset"] in started_on:
        arm = found["machine"] in ("arm64", "aarch64")
        x86 = ("x86", "fbgemm", "onednn", "qnnpack")
        order = ("qnnpack", "x86", "fbgemm", "onednn") if arm else x86
        assert found["chosen"] == next(e for e in order if e in found["supported"])
    else:
        # A torch built with fbgemm starts on x86 and will not take 'none' back, so the
        # engine it starts on is kept; the rule for 'none' is checked above on a stand-in.
        assert found["chosen"] == found["start"] == found["reset"]
    if found["machine"] in ("x86_64", "amd64"):
        assert found["chosen"] in ("x86", "fbgemm")
    by_hand = found["by_hand"]
    assert [found["picked"], found["after_quantize"], found["after_load"]] == [by_hand] * 3
    assert len(found["names"]) == 3
    assert set(found["names"]) <= set(CLASSES)
    fresh = _check("int8_load_is_light")
    kept = fresh["before"] not in started_on
    assert fresh["after"] == (fresh["before"] if kept else found["chosen"])


@needs_torch
def test_the_child_entry_writes_every_contract_file_with_outputs_in_holdout_order() -> None:
    found = _check("child_entry")
    assert found["returncode"] == 0, found["stderr"]
    assert found["files"] == ["fp32.npy", "int8.npy", "model.int8.pt", "status.json"]
    assert found["keys"] == found["contract"] == CONTRACT
    status = found["status"]
    assert (status["ok"], status["reason"]) == (True, None)
    assert status["classes"] == CLASSES
    assert status["calibrated_on"] == 5
    assert status["unreadable"] == {"calibration": 1, "holdout": 2}
    assert status["bytes"] == {"fp32": found["fp32_bytes"], "int8": found["int8_bytes"]}
    assert status["engine"] == found["meta_engine"]
    assert status["engine"] in net.INT8_ENGINES
    assert status["scheme"] == net.INT8_SCHEME
    assert status["torch"]
    assert sorted(status["seconds"]) == ["calibrate", "fp32", "int8"]
    assert min(status["seconds"].values()) >= 0
    assert found["shapes"] == [[8, 3], [8, 3]]
    assert found["dtypes"] == ["float32", "float32"]
    # Each row is its own path's prediction, so a row out of order would show here.
    assert found["rows_differ"]
    assert found["fp32_gap"] < 1e-6
    assert found["int8_gap"] < 1e-6
    # The missing path and the file that is not an image are both blanks, as in a fit.
    assert found["blank_rows_equal"]


@needs_torch
def test_the_child_downloads_nothing_dials_nothing_and_calibrates_the_same_twice() -> None:
    found = _check("child_entry")
    assert found["downloaded"] == []
    assert found["dialled"] == []
    assert found["in_process"] == 0
    assert found["same_again"]


@needs_torch
def test_the_child_exits_3_with_its_reason_for_a_network_trained_from_zero() -> None:
    refused = _check("child_entry")["refused"]
    assert refused["returncode"] == quant.EXIT_REFUSED
    assert refused["files"] == ["status.json"]
    assert sorted(refused["status"]) == CONTRACT
    assert refused["status"]["ok"] is False
    assert refused["status"]["reason"] == (
        "simple_cnn was trained from zero, and only a pretrained resnet gets an int8 copy"
    )


@needs_torch
def test_a_file_that_is_no_network_is_an_error_that_leaves_no_int8_file() -> None:
    failed = _check("child_entry")["failed"]
    assert failed["returncode"] not in (0, quant.EXIT_REFUSED)
    assert failed["files"] == ["status.json"]
    assert failed["status"]["ok"] is False
    assert "is not a network an iterate image run saved" in failed["status"]["reason"]
    assert "weights_only" not in failed["status"]["reason"]
    # The host shows the tail of the child's output for an error, so the reason is there too.
    assert failed["status"]["reason"] in failed["stderr"]


@needs_torch
def test_loading_an_int8_file_keeps_pandas_sklearn_and_lightgbm_out_of_the_users_process() -> None:
    found = _check("int8_load_is_light")
    assert "error" not in found, found.get("error")
    assert found["heavy"] == []
    assert found["here"] == []
    assert len(found["names"]) == 3
    assert set(found["names"]) <= set(CLASSES)
    assert found["repr"] == "SavedModel(resnet18, 3 classes, 32 px, int8, on cpu)"
    named = ("deprecated", "observer", "TypedStorage")
    assert [w for w in found["warned"] if any(n in w for n in named)] == []
