"""Image datasets behind the tabular seam.

A vision dataset is a CSV whose one feature column holds image paths, or a folder
with one subfolder per class. Either way the split, the sealed holdout, scoring and
memory are the tabular ones, unchanged. This module recognises the path column,
reads a class-folder tree into the same shape, makes paths absolute so a kernel in
its own working directory can open them, fingerprints the image bytes so the data
version covers what the model actually sees, copies every image under a name
derived from its bytes so nothing the kernel sees can carry a class, and describes
the images for the supervisor. It never decodes pixels: headers only.
"""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from statistics import median
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from iterate import userconfig
from iterate.adapters.data.inside import Paths, copy_command
from iterate.adapters.data.tabular import (
    DEFAULT_SEED,
    DEFAULT_TEST_SIZE,
    TabularDataset,
    dataset_from_frames,
    split_frame,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

log = logging.getLogger(__name__)

IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tif", ".tiff", ".webp"})
IMAGE_COLUMN = "image"
LABEL_COLUMN = "label"
# Subfolder pairs that mean the folder carries its own split.
SPLIT_FOLDERS = (("train", "test"), ("train", "val"), ("train", "holdout"))
_DETECT_SAMPLE = 20
# One fixed timestamp on every copy: a write time is a side channel.
_FIXED_MTIME = 0


@dataclass(frozen=True)
class ImageColumn:
    """Which feature column holds the paths, and the folder each side's paths resolve
    against: the training CSV's, and the holdout CSV's when the user gave two."""

    column: str
    root: Path
    holdout_root: Path | None = None


class OutsideDataError(ValueError):
    """An image path in a CSV that does not lead to a file inside the folder the CSV is
    in. ``command``, when set, ends the message: a copy command for a caller to print on
    a line of its own."""

    def __init__(self, reason: str, *, command: str | None = None) -> None:
        super().__init__(f"{reason}: {command}" if command else reason)
        self.reason = reason
        self.command = command


def refuse_outside(values: Iterable[str], csv_path: Path) -> Paths:
    """Every value checked on its physical path against the CSV's own folder, before any
    of them is read. Returns that folder's paths for reuse."""
    paths = Paths(csv_path.resolve().parent)
    bad = [v for v in dict.fromkeys(values) if not paths.within(paths.physical(v))]
    if not bad:
        return paths
    value, link = next(
        ((v, link) for v in bad if (link := paths.link_out(v)) is not None), (bad[0], None)
    )
    head = (
        f"{csv_path}: {len(bad)} image path(s) lead outside {paths.root}, the folder this CSV "
        f"is in, e.g. {value!r}"
    )
    if link is not None:
        named = (
            f"{head}: {os.path.relpath(link, paths.root)} is a link to "
            f"{os.path.realpath(link)}. iterate does not follow links out of the folder you "
            "give it: put the CSV beside the images it names, or "
        )
        # A copy with the links replaced still names the original folder in an absolute row.
        if os.path.isabs(value):
            raise OutsideDataError(
                f"{named}write its image paths relative to {paths.root}, and the refusal "
                "then prints a copy command that replaces the links"
            )
        raise OutsideDataError(
            f"{named}copy the folder with the links replaced and pass the copy",
            command=copy_command(paths.root),
        )
    raise OutsideDataError(
        f"{head}. iterate reads only the data you give it: put those images under that "
        "folder and write their paths relative to it, or drop those rows"
    )


def _image_values(frame: pd.DataFrame, features: Sequence[str]) -> pd.Series | None:
    if len(features) != 1:
        return None
    values = frame[features[0]].dropna().astype(str)
    if values.empty or not values.map(lambda v: Path(v).suffix.lower() in IMAGE_SUFFIXES).all():
        return None
    return values


def _on_disk(values: pd.Series, paths: Paths) -> bool:
    return all(os.path.isfile(paths.physical(v)) for v in values.head(_DETECT_SAMPLE))


def _refuse_missing_holdout(values: pd.Series, holdout_csv: Path, train_csv: Path) -> None:
    """A holdout CSV of its own whose sampled rows are not all files beside it. Rows
    written beside the training CSV are told so, once they are checked inside it."""
    paths = Paths(holdout_csv.resolve().parent)
    sample = list(values.head(_DETECT_SAMPLE))
    missing = [v for v in sample if not os.path.isfile(paths.physical(v))]
    if not missing:
        return
    message = (
        f"{holdout_csv}: {len(missing)} of its first {len(sample)} image paths do not exist "
        f"beside it, in {paths.root}, e.g. {missing[0]!r}"
    )
    try:
        train = refuse_outside(sample, train_csv)
    except OutsideDataError:
        raise OutsideDataError(message) from None
    if _on_disk(pd.Series(sample), train):
        message += (
            f"; they exist beside {train_csv}. Each CSV's image paths are read beside that "
            f"CSV: write them relative to {paths.root}"
        )
    raise OutsideDataError(message)


def detect_image_column(
    frame: pd.DataFrame, features: Sequence[str], csv_path: Path
) -> ImageColumn | None:
    """The feature column holding image files, or None for a tabular frame.

    Strict: exactly one feature column, every non-null value ends in an image
    suffix, and a sample of them exists on disk. A value leading outside the CSV's
    folder is refused before the sample.
    """
    values = _image_values(frame, features)
    if values is None:
        return None
    paths = refuse_outside(values, csv_path)
    return ImageColumn(features[0], Path(paths.root)) if _on_disk(values, paths) else None


def photo_column(frame: pd.DataFrame, csv_path: Path) -> str | None:
    """The one column of a CSV that names photos beside it, whatever other columns there are.

    ``image_column`` makes a photo run of such a list only once the others are left out, which
    takes a yes or a flag. Nothing is refused here: a list that leads outside its folder, or has
    two columns of photos, goes on as a table.
    """
    paths = Paths(csv_path.resolve().parent)
    found = []
    for name in frame.columns:
        # A few cells first, for a long table has many columns that are none.
        if _image_values(frame[[name]].dropna().head(_DETECT_SAMPLE), [name]) is None:
            continue
        values = _image_values(frame, [name])
        if values is None or not all(paths.within(paths.physical(v)) for v in values.unique()):
            continue
        if _on_disk(values, paths):
            found.append(str(name))
    return found[0] if len(found) == 1 else None


def image_column(dataset: TabularDataset, csv_path: Path | None = None) -> ImageColumn | None:
    """``detect_image_column`` for a loaded dataset: the rows of each CSV refused
    against that CSV's own folder, and the holdout's paths resolved there. ``csv_path``
    stands in for both sides of a dataset no loader made."""
    if dataset.sources is not None:
        train_csv, holdout_csv = dataset.sources
    elif csv_path is not None:
        train_csv = holdout_csv = csv_path
    else:
        raise ValueError("a dataset no loader made needs the CSV it came from")
    train = _image_values(dataset.train_features, dataset.features)
    if train is None:
        return None
    holdout = dataset.test_features[dataset.features[0]].dropna().astype(str)
    if train_csv == holdout_csv:
        paths = refuse_outside([*train, *holdout], train_csv)
    else:
        paths = refuse_outside(train, train_csv)
        refuse_outside(holdout, holdout_csv)
    if not _on_disk(train, paths):
        return None
    if train_csv != holdout_csv:
        _refuse_missing_holdout(holdout, holdout_csv, train_csv)
    return ImageColumn(dataset.features[0], Path(paths.root), holdout_csv.resolve().parent)


def resolve_paths(dataset: TabularDataset, column: ImageColumn) -> TabularDataset:
    """The same dataset with every image path physical: absolute, links followed.

    The kernel runs in a temporary directory, so a relative path would resolve
    against the wrong place inside a session. The path written is the one the
    outside check passed, so the hash reads what was checked.
    """

    def absolute(frame: pd.DataFrame, root: Path) -> pd.DataFrame:
        paths = Paths(root)
        real = frame[column.column].map(lambda v: paths.physical(str(v)))
        away = [r for r in dict.fromkeys(real) if not paths.within(r)]
        if away:
            raise OutsideDataError(
                f"{len(away)} image path(s) lead outside {paths.root}, e.g. {away[0]}. iterate "
                "reads only the data you give it"
            )
        out = frame.copy()
        out[column.column] = real
        return out

    return replace(
        dataset,
        train_features=absolute(dataset.train_features, column.root),
        test_features=absolute(dataset.test_features, column.holdout_root or column.root),
    )


# ─── folders ──────────────────────────────────────────────────────────────


def split_folders(folder: Path) -> tuple[Path, Path] | None:
    """(train, holdout) subfolders when the folder carries its own split, else None."""
    names = {p.name.lower(): p for p in folder.iterdir() if p.is_dir()}
    for train, holdout in SPLIT_FOLDERS:
        if train in names and holdout in names:
            return names[train], names[holdout]
    return None


def frame_from_folder(folder: Path) -> pd.DataFrame:
    """One row per image under ``<folder>/<class>/<file>``; the label is the class folder."""
    rows: list[dict[str, str]] = []
    class_dirs = sorted(p for p in folder.iterdir() if p.is_dir() and not p.name.startswith("."))
    for class_dir in class_dirs:
        for file in sorted(class_dir.iterdir()):
            if (
                file.is_file()
                and not file.name.startswith(".")
                and file.suffix.lower() in IMAGE_SUFFIXES
            ):
                rows.append({IMAGE_COLUMN: str(file.resolve()), LABEL_COLUMN: class_dir.name})
    if not rows:
        raise ValueError(f"{folder}: no images found under class folders")
    return pd.DataFrame(rows)


def load_image_folder(
    folder: str | Path, *, test_size: float = DEFAULT_TEST_SIZE, seed: int = DEFAULT_SEED
) -> TabularDataset:
    """A class-folder tree as a dataset: split here, unless it carries its own split.

    With ``train/`` and ``test/`` (or ``val/``, ``holdout/``) inside, those two are
    the split and any other subfolder is ignored, with a warning.
    """
    root = Path(folder)
    if (pair := split_folders(root)) is not None:
        ignored = sorted(
            p.name
            for p in root.iterdir()
            if p.is_dir() and not p.name.startswith(".") and p not in pair
        )
        if ignored:
            log.warning(
                "%s: using %s and %s; ignoring %s", root, pair[0].name, pair[1].name, ignored
            )
        return dataset_from_frames(
            frame_from_folder(pair[0]), frame_from_folder(pair[1]), LABEL_COLUMN, seed=seed
        )
    return split_frame(frame_from_folder(root), LABEL_COLUMN, test_size=test_size, seed=seed)


def load_image_split(
    train_folder: str | Path, holdout_folder: str | Path, *, seed: int = DEFAULT_SEED
) -> TabularDataset:
    """Two class-folder trees the user split themselves."""
    return dataset_from_frames(
        frame_from_folder(Path(train_folder)),
        frame_from_folder(Path(holdout_folder)),
        LABEL_COLUMN,
        seed=seed,
    )


# ─── bytes ────────────────────────────────────────────────────────────────


def file_hashes(paths: Iterable[str]) -> dict[str, str | None]:
    """sha256 of every file's bytes, keyed by path; None where the file is missing."""
    out: dict[str, str | None] = {}
    for p in paths:
        try:
            out[p] = hashlib.sha256(Path(p).read_bytes()).hexdigest()
        except OSError:
            out[p] = None
    return out


def _all_paths(dataset: TabularDataset, column: ImageColumn) -> list[str]:
    return [
        str(p)
        for p in (*dataset.train_features[column.column], *dataset.test_features[column.column])
    ]


def content_hash(
    dataset: TabularDataset, column: ImageColumn, hashes: dict[str, str | None]
) -> str:
    """A data version covering the CSV and the image bytes behind it, in frame order."""
    digest = hashlib.sha256(dataset.data_hash.encode())
    for p in _all_paths(dataset, column):
        digest.update((hashes.get(p) or "missing").encode())
    return digest.hexdigest()[:16]


def materialise(
    dataset: TabularDataset,
    column: ImageColumn,
    hashes: dict[str, str | None],
    into: Path,
) -> tuple[TabularDataset, Path]:
    """Copy every image into ``into/<version>/`` under a name derived from its bytes.

    The kernel only ever sees these paths. The name is the file's own sha256, which
    carries nothing the bytes do not; there is no suffix, since a format could be a
    label; every copy gets one fixed mtime; a missing file maps to an opaque path
    that does not exist. Copies are written to a temporary name and renamed, so an
    interrupted copy never sits in a slot.
    """
    version = content_hash(dataset, column, hashes)
    target_dir = into / version
    target_dir.mkdir(parents=True, exist_ok=True)
    mapping: dict[str, str] = {}
    for source in dict.fromkeys(_all_paths(dataset, column)):
        digest = hashes.get(source)
        if digest is None:
            mapping[source] = str(
                target_dir / f"missing-{hashlib.sha256(source.encode()).hexdigest()[:16]}"
            )
            continue
        destination = target_dir / digest[:16]
        if not destination.exists():
            partial = target_dir / f".{digest[:16]}.part"
            shutil.copyfile(source, partial)
            os.utime(partial, (_FIXED_MTIME, _FIXED_MTIME))
            os.replace(partial, destination)
        mapping[source] = str(destination)

    def rewritten(frame: pd.DataFrame) -> pd.DataFrame:
        out = frame.copy()
        out[column.column] = out[column.column].map(lambda v: mapping[str(v)])
        return out

    return (
        replace(
            dataset,
            train_features=rewritten(dataset.train_features),
            test_features=rewritten(dataset.test_features),
            data_hash=version,
        ),
        target_dir,
    )


# ─── profile ──────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class ImageProfile:
    """Host-computed facts about the images, for the supervisor and the coder."""

    n_train: int
    n_test: int
    column: str
    classes: int
    class_balance: tuple[tuple[str, float], ...]
    target_spread: tuple[float, float, float, float] | None
    widths: tuple[int, int, int]
    heights: tuple[int, int, int]
    portrait_share: float
    modes: tuple[tuple[str, float], ...]
    formats: tuple[tuple[str, float], ...]
    unreadable: int
    shared_across_split: int
    facts: tuple[str, ...] = ()
    short_sides: tuple[int, int, int] = (0, 0, 0)
    per_class: tuple[int, int, int] = (0, 0, 0)

    def render(self) -> str:
        w, h = self.widths, self.heights
        if self.target_spread is not None:
            mean, std, low, high = self.target_spread
            target = (
                "Target: a number, so this is regression. "
                f"Spread: mean={mean:.4g}, std={std:.4g}, min={low:.4g}, max={high:.4g}."
            )
        else:
            # Only the six largest shares are shown, so the smallest class reaches the
            # reader through these counts and nowhere else.
            target = (
                f"Classes: {self.classes}. Class balance: "
                + ", ".join(f"{c!r}: {p:.0%}" for c, p in self.class_balance[:6])
                + ". Training images per class: smallest {}, median {}, largest {}.".format(
                    *self.per_class
                )
            )
        lines = [
            f"Rows: {self.n_train} train / {self.n_test} test (sealed holdout). "
            "Every row is one image.",
            f"Image column: {self.column!r} (absolute paths). {target}",
            f"Width min/median/max: {w[0]}/{w[1]}/{w[2]}; height {h[0]}/{h[1]}/{h[2]}; "
            f"{self.portrait_share:.0%} portrait.",
            "Modes: "
            + ", ".join(f"{m} {p:.0%}" for m, p in self.modes)
            + ". Formats: "
            + ", ".join(f"{f} {p:.0%}" for f, p in self.formats)
            + ".",
            f"Unreadable files: {self.unreadable}. Byte-identical images in both splits: "
            f"{self.shared_across_split}.",
        ]
        if self.facts:
            told = " ".join(self.facts)
            lines.append(told if told.startswith("Data checks") else "Data checks: " + told)
        return "\n".join(lines)


def profile_images(
    dataset: TabularDataset, column: ImageColumn, hashes: dict[str, str | None]
) -> ImageProfile:
    """Describe the TRAINING images from file headers only.

    The holdout contributes nothing but its hashes, for the count of images that
    sit byte-identical in both splits, which the split itself cannot see.
    """
    from PIL import Image, UnidentifiedImageError

    train_paths = [str(p) for p in dataset.train_features[column.column]]
    widths: list[int] = []
    heights: list[int] = []
    modes: Counter[str] = Counter()
    formats: Counter[str] = Counter()
    unreadable = sum(1 for p in train_paths if hashes.get(p) is None)
    for p in train_paths:
        if hashes.get(p) is None:
            continue
        try:
            with Image.open(p) as im:
                widths.append(im.width)
                heights.append(im.height)
                modes[im.mode] += 1
                formats[im.format or "unknown"] += 1
        except (UnidentifiedImageError, OSError):
            unreadable += 1

    seen = len(widths)
    train_digests = {hashes[p] for p in train_paths if hashes.get(p)}
    test_digests = {
        hashes[str(p)] for p in dataset.test_features[column.column] if hashes.get(str(p))
    }
    classification = dataset.task == "classification"
    counts = (
        dataset.train_target.astype(str).value_counts(normalize=True)
        if classification
        else dataset.train_target.iloc[0:0]
    )
    sizes = (
        sorted(int(n) for n in dataset.train_target.astype(str).value_counts())
        if classification
        else []
    )
    per_class = (sizes[0], int(median(sizes)), sizes[-1]) if sizes else (0, 0, 0)
    spread = None
    if not classification:
        # Over the numbers only: the vision target refuses the rest, with a count.
        numbers = pd.to_numeric(dataset.train_target, errors="coerce")
        target = numbers[np.isfinite(numbers)]
        spread = (
            float(target.mean()),
            float(target.std()),
            float(target.min()),
            float(target.max()),
        )

    def extent(values: list[int]) -> tuple[int, int, int]:
        return (min(values), int(median(values)), max(values)) if values else (0, 0, 0)

    def shares(counter: Counter[str]) -> tuple[tuple[str, float], ...]:
        return tuple((k, n / seen) for k, n in counter.most_common()) if seen else ()

    portrait = sum(1 for w, h in zip(widths, heights, strict=True) if h > w)
    shorts = [min(w, h) for w, h in zip(widths, heights, strict=True)]
    return ImageProfile(
        n_train=dataset.n_train,
        n_test=dataset.n_test,
        column=column.column,
        classes=int(dataset.train_target.nunique()) if classification else 0,
        class_balance=tuple((str(k), float(v)) for k, v in counts.items()),
        target_spread=spread,
        widths=extent(widths),
        heights=extent(heights),
        portrait_share=(portrait / seen) if seen else 0.0,
        modes=shares(modes),
        formats=shares(formats),
        unreadable=unreadable,
        shared_across_split=len(train_digests & test_digests),
        facts=dataset.facts,
        short_sides=extent(shorts),
        per_class=per_class,
    )


# ─── prepare ──────────────────────────────────────────────────────────────

_SIZE_STEP = 32
_SIZE_FLOOR = 32
_SIZE_CEILING = 160


def image_cache_dir() -> Path:
    """Where byte-named copies live: outside every project and never under .iterate,
    where one hop up from a holdout copy would reach the linked workspace's
    holdout.csv."""
    return userconfig.cache_dir() / "images"


def default_image_size(profile: ImageProfile) -> int:
    """The size the images carry without upscaling: the median short side rounded
    down to a multiple of 32, from 32 to 160."""
    short = profile.short_sides[1] or min(profile.widths[1], profile.heights[1])
    return max(_SIZE_FLOOR, min(_SIZE_CEILING, short // _SIZE_STEP * _SIZE_STEP))


@dataclass(frozen=True)
class Prepared:
    """A dataset ready for the vision target: byte-named copies, the column that holds
    them, the header profile, where the copies are, the size to train at, and the
    holdout images left out as byte copies of a training image."""

    dataset: TabularDataset
    column: ImageColumn
    profile: ImageProfile
    cache_dir: Path
    image_size: int
    dropped: tuple[str, ...] = ()


def _without_twins(
    dataset: TabularDataset, column: ImageColumn, hashes: dict[str, str | None]
) -> tuple[TabularDataset, list[str]]:
    """A holdout this harness split loses the images whose bytes, or whose path, sit in
    training, the rule the linker's split uses; a holdout the user gave is theirs as
    given. The path counts too because a missing file has no bytes to compare."""
    if dataset.user_split:
        return dataset, []
    train = [str(p) for p in dataset.train_features[column.column]]
    seen = {d for p in train if (d := hashes.get(p)) is not None}
    named = set(train)
    holdout = dataset.test_features[column.column]
    twin = holdout.map(lambda p: str(p) in named or hashes.get(str(p)) in seen).to_numpy(dtype=bool)
    if not twin.any():
        return dataset, []
    if twin.all():
        raise ValueError(
            "every holdout image is a byte copy of a training image, so the split leaves no "
            "holdout rows; add images that are not copies, or pass --train and --holdout"
        )
    keep = [i for i, t in enumerate(twin) if not t]
    return (
        replace(
            dataset,
            test_features=dataset.test_features.iloc[keep],
            test_target=dataset.test_target.iloc[keep],
        ),
        [str(p) for p, t in zip(holdout, twin, strict=True) if t],
    )


def _monitor_brief(csv_path: Path) -> list[str]:
    from iterate.adapters.data import monitor

    folder = csv_path.resolve().parent
    if (folder / monitor.REPORT_JSON).is_symlink():
        return []
    report = monitor.load(folder)
    return [report.brief()] if report is not None else []


def prepare_images(
    dataset: TabularDataset,
    csv_path: Path,
    *,
    into: Path | None = None,
    facts: Sequence[str] = (),
) -> Prepared:
    """The Day 1 pieces in order, for a dataset about to reach the vision target: find
    the path column, make paths absolute, hash, leave byte copies of a training image
    out of a holdout this harness split, profile, then copy under byte names. The
    monitor's brief beside the CSV, when there is one, and ``facts`` join the
    dataset's facts after the ones it has; all of them are counts, never a row."""
    column = image_column(dataset, csv_path)
    if column is None:
        raise ValueError(f"{csv_path}: the feature column does not hold image paths")
    resolved = resolve_paths(dataset, column)
    hashes = file_hashes(_all_paths(resolved, column))
    resolved, dropped = _without_twins(resolved, column, hashes)
    told = [*resolved.facts, *_monitor_brief(csv_path), *facts]
    if dropped:
        told.append(f"{len(dropped)} holdout images left out as byte copies of training images.")
    resolved = replace(resolved, facts=tuple(told))
    profile = profile_images(resolved, column, hashes)
    copied, cache_dir = materialise(resolved, column, hashes, into or image_cache_dir())
    return Prepared(copied, column, profile, cache_dir, default_image_size(profile), tuple(dropped))


__all__ = [
    "IMAGE_COLUMN",
    "IMAGE_SUFFIXES",
    "LABEL_COLUMN",
    "SPLIT_FOLDERS",
    "ImageColumn",
    "ImageProfile",
    "OutsideDataError",
    "Prepared",
    "content_hash",
    "default_image_size",
    "detect_image_column",
    "file_hashes",
    "frame_from_folder",
    "image_cache_dir",
    "image_column",
    "load_image_folder",
    "load_image_split",
    "materialise",
    "photo_column",
    "prepare_images",
    "profile_images",
    "refuse_outside",
    "resolve_paths",
    "split_folders",
]
