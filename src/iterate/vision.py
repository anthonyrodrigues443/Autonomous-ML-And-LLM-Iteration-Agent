"""Open the network an image run saved, and predict with it.

    from iterate.vision import load

    model = load(".iterate/runs/<run_id>/best_model.pt")
    model.predict(["a.jpg", "b.jpg"])

An int8 copy, best_model.int8.pt beside it, opens the same way and runs on the CPU only.
Imports only `iterate.targets.net` and `iterate.targets.quant`, so an app that loads a
model gets numpy, PIL and torch and none of the agent. Nothing is downloaded: the weights
are in the file.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy as np


class SavedModel:
    """`images` is a list of paths, PIL images or HWC uint8 arrays. Each is resized and
    normalised the way the run's own fits were."""

    def __init__(self, meta: dict[str, Any], network: Any, device: str) -> None:
        self.meta = meta
        self.device = device
        self._network = network

    @property
    def task(self) -> str:
        return str(self.meta["task"])

    @property
    def classes(self) -> list[Any]:
        return list(self.meta["classes"] or [])

    def predict(self, images: Sequence[Any]) -> list[Any]:
        """One class name per image, or one number per image in the label's own units."""
        out = self._outputs(images)
        if self.task == "regression":
            centre, spread = float(self.meta["label_centre"]), float(self.meta["label_spread"])
            return [float(v) * spread + centre for v in out]
        classes = self.classes
        return [classes[int(i)] for i in out.argmax(axis=1)]

    def predict_proba(self, images: Sequence[Any]) -> np.ndarray:
        """One row per image, one column per entry of `classes`."""
        if self.task == "regression":
            raise ValueError("this model predicts a number: call predict(images)")
        return self._outputs(images)

    def _outputs(self, images: Sequence[Any]) -> np.ndarray:
        import numpy as np
        from PIL import Image

        from iterate.targets import net

        if isinstance(images, str | bytes | Path):
            one = images if isinstance(images, bytes) else str(images)
            raise TypeError(f"predict takes a list of images: predict([{one!r}])")
        # An (N, H, W) grey stack cannot be told from one HWC image: pass list(stack).
        if isinstance(images, np.ndarray) and images.ndim < 4:
            raise TypeError("predict takes a list of images: predict([array])")
        if isinstance(images, Image.Image):
            raise TypeError("predict takes a list of images: predict([image])")
        items = list(images)
        if not items:
            shape = (0,) if self.task == "regression" else (0, int(self.meta["outputs"]))
            return np.zeros(shape, dtype=np.float64)
        torch = net.torch_at_least()
        size, device = int(self.meta["image_size"]), torch.device(self.device)
        parts = [
            net._predict(
                torch,
                self._network,
                net.pixels_of(items[start : start + net.EMBED_BATCH], size, first=start),
                device,
                self.task,
            )
            for start in range(0, len(items), net.EMBED_BATCH)
        ]
        return np.concatenate(parts)

    def __repr__(self) -> str:
        what = "a number" if self.task == "regression" else f"{len(self.classes)} classes"
        backbone, size = self.meta["recipe"]["backbone"], self.meta["image_size"]
        int8 = ", int8" if self.meta.get("precision") == "int8" else ""
        return f"SavedModel({backbone}, {what}, {size} px{int8}, on {self.device})"


def load(path: str | Path, *, device: str | None = None) -> SavedModel:
    """The network in `path`, ready to predict, on `device` or the best one here. An
    int8 copy runs on the CPU only."""
    from iterate.targets import net, quant

    torch = net.torch_at_least()
    try:
        with quant.quiet():
            saved = torch.load(Path(path), map_location="cpu", weights_only=True)
    except OSError:
        raise
    except Exception:
        # torch's own message tells the reader to pass weights_only=False, which runs
        # whatever code the file holds.
        raise ValueError(
            f"{path} is not a network an iterate image run saved: torch will not open it "
            "as plain weights"
        ) from None
    meta = net.checked_meta(saved, path)
    if meta["format"] == net.INT8_FORMAT:
        return _int8(torch, saved, meta, path, device)
    network = net.model_for(torch, meta["recipe"], int(meta["outputs"]), None, pretrained=False)
    try:
        network.load_state_dict(saved["state_dict"])
    except RuntimeError:
        raise ValueError(
            f"{path} cannot be opened: its weights do not fit the "
            f"{meta['recipe']['backbone']} it names"
        ) from None
    chosen = net.pick_device(torch, device)
    return SavedModel(meta, network.to(chosen).eval(), chosen)


def _int8(
    torch: Any, saved: Any, meta: dict[str, Any], path: str | Path, device: str | None
) -> SavedModel:
    from iterate.targets import quant

    source = meta["quantization"]["source_sha256"]
    if device is not None and str(device).split(":")[0] != "cpu":
        raise ValueError(
            f"{path} is an int8 copy, which runs on the CPU only: load it with device='cpu', "
            f"or load {quant.fp32_beside(path, source)} to run on {device}"
        )
    if (missing := quant.eager_int8_missing(torch)) is not None:
        raise RuntimeError(
            f"{path} is an int8 copy, and torch {torch.__version__} has no {missing} to run "
            f"it: load {quant.fp32_beside(path, source)} instead"
        )
    quant.pick_engine(torch)
    network = quant.skeleton(torch, meta)
    try:
        with quant.quiet():
            network.load_state_dict(saved["state_dict"])
    # torch's int8 modules read each scale and zero point with float() and int() and no
    # check first: more than one number, or a NaN or infinite zero point, raises ValueError
    # or OverflowError. A NaN or infinite scale loads.
    except (RuntimeError, KeyError, ValueError, OverflowError, TypeError):
        raise ValueError(
            f"{path} cannot be opened: its weights do not fit the int8 "
            f"{meta['recipe']['backbone']} it names"
        ) from None
    return SavedModel(meta, network, "cpu")


__all__ = ["SavedModel", "load"]
