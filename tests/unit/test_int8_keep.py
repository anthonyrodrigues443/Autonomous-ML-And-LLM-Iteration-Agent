"""The int8 copy's host side with no torch: the keep rule and its margin per metric, the
time the step is planned to take against the cap and --until, the calibration list,
and the checks on what the child writes."""

from __future__ import annotations

import hashlib
import json
import math
import os
import pickle
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from collections import Counter
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import pytest

from iterate.core import evals, prices, serving
from iterate.deliver import int8
from iterate.targets import net
from tests.unit import evals_fixtures as fx

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

pytestmark = pytest.mark.unit

_FLOWERS = 1636


@pytest.fixture(autouse=True)
def _no_stop_outlives_its_test() -> Iterator[None]:
    """A stop typed with no step running is kept for the step, which would carry it into the
    next test."""
    int8._STATE.clear()
    yield
    int8._STATE.clear()


def _scores(**values: float) -> dict[str, float]:
    return dict(values)


# ─── the keep rule ───


def test_an_accuracy_a_little_under_fp32_is_kept_and_one_further_under_is_not() -> None:
    kept = int8.judge(
        "accuracy", _scores(accuracy=0.9731), _scores(accuracy=0.9691), holdout=_FLOWERS
    )
    assert kept.kept
    assert kept.allowed == pytest.approx(0.25 * (1 - 0.9731))
    assert "accuracy 0.9691 on the CPU, 0.0040 under fp32's 0.9731" in kept.words
    assert "allowed" not in kept.words

    lost = int8.judge(
        "accuracy", _scores(accuracy=0.9731), _scores(accuracy=0.9611), holdout=_FLOWERS
    )
    assert not lost.kept
    assert lost.drop == pytest.approx(0.012)
    assert "accuracy 0.9611 on the CPU, 0.0120 under fp32's 0.9731" in lost.words
    assert "more than the 0.0067 allowed (a quarter of fp32's errors)" in lost.words


def test_at_an_fp32_of_0_99_the_margin_is_a_quarter_of_its_errors() -> None:
    assert int8.allowed_drop(0.99) == pytest.approx(0.0025)
    fp32 = _scores(accuracy=0.99)
    assert int8.judge("accuracy", fp32, _scores(accuracy=0.9876), holdout=10_000).kept
    # Exactly the margin is kept: scores are counts of images, so the edge is reached.
    assert int8.judge("accuracy", fp32, _scores(accuracy=0.9875), holdout=10_000).kept
    lost = int8.judge("accuracy", fp32, _scores(accuracy=0.9870), holdout=10_000)
    assert not lost.kept
    assert "more than the 0.0025 allowed (a quarter of fp32's errors)" in lost.words


def test_the_margin_is_never_over_one_point_and_nothing_at_a_perfect_fp32() -> None:
    assert int8.allowed_drop(0.5) == pytest.approx(0.01)
    assert int8.allowed_drop(0.96) == pytest.approx(0.01)
    assert int8.allowed_drop(1.0) == pytest.approx(0.0)
    lost = int8.judge("accuracy", _scores(accuracy=0.8), _scores(accuracy=0.785), holdout=5000)
    assert not lost.kept
    assert "more than the 0.0100 allowed (one point, the most allowed)" in lost.words
    perfect = _scores(accuracy=1.0)
    assert int8.judge("accuracy", perfect, perfect, holdout=5000).kept
    assert not int8.judge("accuracy", perfect, _scores(accuracy=0.9998), holdout=5000).kept


def test_an_int8_copy_that_scores_higher_is_kept_and_says_by_how_much() -> None:
    verdict = int8.judge(
        "accuracy", _scores(accuracy=0.9731), _scores(accuracy=0.9743), holdout=_FLOWERS
    )
    assert verdict.kept
    assert verdict.drop == pytest.approx(-0.0012)
    assert "accuracy 0.9743 on the CPU, 0.0012 over fp32's 0.9731" in verdict.words
    same = int8.judge("accuracy", _scores(accuracy=0.9), _scores(accuracy=0.9), holdout=5000)
    assert same.kept
    assert "the same as fp32's 0.9000" in same.words


def test_the_recorded_score_is_printed_beside_the_cpu_one_and_is_never_the_bar() -> None:
    verdict = int8.judge(
        "accuracy",
        _scores(accuracy=0.9731),
        _scores(accuracy=0.9700),
        holdout=_FLOWERS,
        recorded=0.9900,
    )
    assert verdict.kept
    assert "0.0031 under fp32's 0.9731 (recorded 0.9900; one image of 1,636 is 0.0006)" in (
        verdict.words
    )


def test_a_holdout_of_two_thousand_images_or_more_does_not_count_images() -> None:
    small = int8.judge("accuracy", _scores(accuracy=0.9), _scores(accuracy=0.9), holdout=1999)
    large = int8.judge("accuracy", _scores(accuracy=0.9), _scores(accuracy=0.9), holdout=2000)
    assert "one image of 1,999 is 0.0005" in small.words
    assert "one image" not in large.words


def test_what_one_image_is_worth_is_said_only_where_it_is_one_over_the_holdout() -> None:
    """900 'no' and 100 'yes', and the int8 copy gets one more 'yes' wrong. That one image
    moves accuracy by 1/1,000, and balanced accuracy and f1 by five times as much."""
    from sklearn.metrics import balanced_accuracy_score, f1_score

    truth = np.array(["no"] * 900 + ["yes"] * 100)
    fp32 = truth.copy()
    fp32[:20], fp32[900:910] = "yes", "no"
    quantized = fp32.copy()
    quantized[910] = "no"

    def scored(predicted: np.ndarray) -> dict[str, float]:
        return {
            "accuracy": float((predicted == truth).mean()),
            "balanced_accuracy": float(balanced_accuracy_score(truth, predicted)),
            "f1": float(f1_score(truth, predicted, pos_label="yes")),
            "log_loss": 0.3,
        }

    f, q = scored(fp32), scored(quantized)
    for metric in ("balanced_accuracy", "f1"):
        verdict = int8.judge(metric, f, q, holdout=1000)
        assert verdict.drop is not None
        assert verdict.drop > 0.004
        assert "one image" not in verdict.words
    for metric in ("accuracy", "log_loss"):
        verdict = int8.judge(metric, f, q, holdout=1000)
        assert verdict.judged_on == "accuracy"
        assert verdict.drop == pytest.approx(0.001)
        assert "(one image of 1,000 is 0.0010)" in verdict.words


def test_a_drop_under_a_ten_thousandth_is_printed_at_the_places_that_show_it() -> None:
    kept = int8.judge(
        "roc_auc", {"roc_auc": 0.99991}, {"roc_auc": 0.999907}, holdout=5000, recorded=0.999
    )
    assert kept.kept
    assert kept.words == (
        "roc_auc 0.999907 on the CPU, 0.000003 under fp32's 0.999910 (recorded 0.999000)"
    )
    lost = int8.judge("roc_auc", {"roc_auc": 0.99999}, {"roc_auc": 0.999986}, holdout=5000)
    assert not lost.kept
    assert lost.words == (
        "roc_auc 0.999986 on the CPU, 0.000004 under fp32's 0.999990, more than the 0.000002 "
        "allowed (a quarter of fp32's distance from 1)"
    )
    noise = int8.judge("roc_auc", {"roc_auc": 0.9731}, {"roc_auc": 0.9731 - 1e-16}, holdout=5000)
    assert noise.words == "roc_auc 0.9731 on the CPU, the same as fp32's 0.9731"


@pytest.mark.parametrize(
    "metric",
    [
        "accuracy",
        "balanced_accuracy",
        "f1",
        "f1_macro",
        "precision_weighted",
        "recall_micro",
        "roc_auc",
        "roc_auc_ovr",
        "average_precision",
        "jaccard",
        "jaccard_macro",
        "top_k_accuracy",
        "matthews_corrcoef",
        "d2_log_loss_score",
        "f1 of Black-grass",
        "average_precision of 1",
    ],
)
def test_a_metric_where_higher_is_better_is_judged_as_it_is(metric: str) -> None:
    verdict = int8.judge(
        metric,
        {"accuracy": 0.5, metric: 0.9},
        {"accuracy": 0.1, metric: 0.895},
        holdout=5000,
    )
    assert verdict.judged_on == metric
    assert verdict.kept
    assert verdict.allowed == pytest.approx(0.01)


def test_every_classification_metric_where_higher_is_better_is_judged_as_it_is() -> None:
    from iterate.core import scoring

    for metric in scoring.CLASSIFICATION_METRICS:
        assert int8.judged_as_itself(metric) == (scoring.direction(metric) == "maximize")
    assert not int8.judged_as_itself("rmse")


@pytest.mark.parametrize("metric", ["log_loss", "brier", "brier_score"])
def test_a_loss_is_judged_on_accuracy(metric: str) -> None:
    fp32 = {"accuracy": 0.95, metric: 0.5}
    assert int8.judge(metric, fp32, {"accuracy": 0.948, metric: 0.1}, holdout=5000).kept
    lost = int8.judge(metric, fp32, {"accuracy": 0.9, metric: 0.5}, holdout=5000)
    assert lost.judged_on == "accuracy"
    assert not lost.kept


def test_a_log_loss_run_is_judged_on_accuracy_and_prints_both_log_losses() -> None:
    verdict = int8.judge(
        "log_loss",
        {"accuracy": 0.9500, "log_loss": 0.2000},
        {"accuracy": 0.9480, "log_loss": 0.2500},
        holdout=5000,
        recorded=0.1900,
    )
    assert verdict.kept
    assert (verdict.judged_on, verdict.fp32, verdict.int8) == ("accuracy", 0.95, 0.948)
    assert verdict.words == (
        "accuracy 0.9480 on the CPU, 0.0020 under fp32's 0.9500, judged on accuracy for a "
        "log_loss run; log_loss 0.2500 against fp32's 0.2000 (recorded 0.1900)"
    )


@pytest.mark.parametrize(
    "scored",
    [None, {}, {"accuracy": math.nan}, {"accuracy": math.inf}, {"f1": 0.9}],
)
def test_a_nan_or_missing_int8_score_is_not_kept(scored: dict[str, float] | None) -> None:
    verdict = int8.judge("accuracy", _scores(accuracy=0.9), scored, holdout=5000)
    assert not verdict.kept
    assert verdict.words == "the int8 copy could not be scored"
    assert (verdict.int8, verdict.drop) == (None, None)


def test_an_fp32_that_could_not_be_scored_holds_no_copy() -> None:
    verdict = int8.judge("accuracy", {"accuracy": math.nan}, _scores(accuracy=0.9), holdout=50)
    assert not verdict.kept
    assert "fp32 could not be scored on the CPU" in verdict.words


# ─── the time it is planned to take ───


def test_the_estimate_is_two_holdout_passes_and_the_calibration_at_the_tables_fp32_rate() -> None:
    table = prices.shipped().cpu_reference.backbone_ms["resnet18"]
    seconds = int8.estimate_seconds("resnet18", 224, holdout=_FLOWERS, calibration=512)
    rate = table["224"] / 1000
    assert seconds == pytest.approx(
        int8.STARTUP_SECONDS + int8.HEADROOM * rate * (2 * _FLOWERS + 512)
    )
    # A size the table did not measure is read between the two it did, as serving reads it.
    between = serving._interpolate(table, serving.BACKBONE_SIZES["resnet18"][1], 160)
    assert int8.estimate_seconds("resnet18", 160, holdout=100, calibration=0) == pytest.approx(
        int8.STARTUP_SECONDS + int8.HEADROOM * between / 1000 * 200
    )
    assert int8.estimate_seconds("efficientnet_b0", 224, holdout=100, calibration=10) is None


def test_the_flowers_winner_fits_the_cap_and_a_large_resnet50_holdout_does_not() -> None:
    flowers = int8.estimate_seconds("resnet18", 224, holdout=_FLOWERS, calibration=512)
    assert flowers is not None
    assert int8.time_check(flowers, now=0.0, deadline=None) is None
    eurosat = int8.estimate_seconds("resnet50", 224, holdout=5400, calibration=512)
    assert eurosat is not None
    assert eurosat > int8.CAP_SECONDS
    said = int8.time_check(eurosat, now=0.0, deadline=None)
    assert said is not None
    assert said.startswith("it would take about ")
    assert said.endswith(" minutes on the CPU, over the 10-minute cap")


def test_a_step_that_would_end_past_until_is_skipped() -> None:
    assert int8.time_check(80.0, now=1000.0, deadline=1200.0) is None
    assert int8.time_check(80.0, now=1000.0, deadline=1050.0) == (
        "it would take about 80 seconds on the CPU, and --until ends in about 50 seconds"
    )
    assert int8.time_check(80.0, now=1000.0, deadline=990.0) == (
        "it would take about 80 seconds on the CPU, and --until has passed"
    )
    assert int8.time_check(300.0, now=0.0, deadline=200.0) == (
        "it would take about 5 minutes on the CPU, and --until ends in about 4 minutes"
    )
    assert int8.time_check(601.0, now=0.0, deadline=10_000.0) == (
        "it would take about 11 minutes on the CPU, over the 10-minute cap"
    )


# ─── the calibration list ───


def _training(per_class: dict[str, int]) -> tuple[list[str], list[str]]:
    paths, labels = [], []
    for label, n in per_class.items():
        for i in range(n):
            paths.append(f"/cache/d/{label}{i:04d}")
            labels.append(label)
    order = np.random.default_rng(0).permutation(len(paths))
    return [paths[i] for i in order], [labels[i] for i in order]


def test_the_calibration_list_is_training_images_only_at_most_512_stratified_and_seeded() -> None:
    per_class = {"a": 3000, "b": 1500, "c": 600, "d": 40, "e": 3}
    paths, labels = _training(per_class)
    holdout = paths[:50]
    chosen = int8.calibration_list(paths, labels, seed=7, holdout=holdout)
    assert len(chosen) == 512
    assert not set(chosen) & set(holdout)
    assert set(chosen) <= set(paths)
    assert chosen == [p for p in paths if p in set(chosen)]  # training order
    counts = Counter(labels[paths.index(p)] for p in chosen)
    left = Counter(label for p, label in zip(paths, labels, strict=True) if p not in holdout)
    total = sum(left.values())
    for label, n in left.items():
        # One per class first, the rest in proportion; a largest remainder moves it by one.
        share = 1 + (512 - len(left)) * (n - 1) / (total - len(left))
        assert abs(counts[label] - share) < 1, (label, counts[label], share)
    assert int8.calibration_list(paths, labels, seed=7, holdout=holdout) == chosen
    assert int8.calibration_list(paths, labels, seed=8, holdout=holdout) != chosen


def test_a_small_training_set_is_calibrated_on_whole_less_any_image_the_holdout_holds() -> None:
    paths, labels = _training({"a": 30, "b": 20})
    assert int8.calibration_list(paths, labels, seed=1) == paths
    shared = {paths[0], paths[5]}
    assert int8.calibration_list(paths, labels, seed=1, holdout=shared) == [
        p for p in paths if p not in shared
    ]


def test_more_classes_than_the_cap_takes_the_largest_shares_and_never_more_than_the_cap() -> None:
    paths, labels = _training({f"k{i:03d}": 2 + i % 3 for i in range(600)})
    chosen = int8.calibration_list(paths, labels, seed=3)
    assert len(chosen) == 512
    assert len(set(chosen)) == 512


# ─── what the child writes ───


_CLASSES = ["cat", "dog", "emu"]


def _status(**changes: Any) -> dict[str, Any]:
    return {
        "ok": True,
        "reason": None,
        "classes": list(_CLASSES),
        "calibrated_on": 500,
        "unreadable": {"calibration": 12, "holdout": 0},
        "bytes": {"fp32": 44_994_827, "int8": 11_300_000},
        "engine": "qnnpack",
        "scheme": net.INT8_SCHEME,
        "torch": "2.14.0",
        "seconds": {"calibrate": 5.5, "fp32": 20.1, "int8": 3.0},
        **changes,
    }


def _write_status(tmp_path: Path, status: Any) -> Path:
    path = tmp_path / "status.json"
    path.write_text(status if isinstance(status, str) else json.dumps(status), encoding="utf-8")
    return path


def test_a_whole_status_is_read_back_as_written(tmp_path: Path) -> None:
    status = _status()
    assert int8.read_status(_write_status(tmp_path, status), classes=_CLASSES) == status
    # The same classes in another order: read_outputs puts the columns back in the run's.
    named = _status(classes=["emu", "cat", "dog"])
    assert int8.read_status(_write_status(tmp_path, named), classes=_CLASSES)["classes"] == [
        "emu",
        "cat",
        "dog",
    ]


def test_a_failed_status_needs_only_its_reason(tmp_path: Path) -> None:
    failed = {"ok": False, "reason": "this torch has no int8 engine"}
    assert int8.read_status(_write_status(tmp_path, failed), classes=_CLASSES) == failed


@pytest.mark.parametrize(
    ("status", "said"),
    [
        ("{not json", "could not be read"),
        ([1, 2], "is not an object"),
        ({"reason": None}, "no true or false 'ok'"),
        ({"ok": "yes"}, "no true or false 'ok'"),
        ({"ok": False, "reason": 3}, "'reason' is not text"),
        (_status(classes=["cat", "dog"]), "names classes"),
        (_status(classes=[0, 1, 2]), "names classes"),
        (_status(calibrated_on=0), "calibrated on 0"),
        (_status(calibrated_on=True), "calibrated on True"),
        (_status(unreadable={"calibration": -1, "holdout": 0}), "'unreadable'"),
        (_status(bytes={"fp32": 10, "int8": "11"}), "'bytes'"),
        (_status(bytes={"fp32": 10}), "'bytes'"),
        (_status(seconds={"calibrate": math.nan, "fp32": 1, "int8": 1}), "'seconds'"),
        (_status(engine=""), "no 'engine'"),
        (_status(scheme=None), "no 'scheme'"),
        (_status(torch=2.14), "no 'torch'"),
    ],
)
def test_a_status_that_is_garbage_is_refused_with_what_is_wrong(
    tmp_path: Path, status: Any, said: str
) -> None:
    with pytest.raises(ValueError, match=said):
        int8.read_status(_write_status(tmp_path, status), classes=_CLASSES)


def _npy(tmp_path: Path, fp32: Any, quantized: Any) -> None:
    np.save(tmp_path / int8.FP32_NPY, fp32)
    np.save(tmp_path / int8.INT8_NPY, quantized)


def test_the_outputs_come_back_as_probabilities_in_the_runs_class_order(tmp_path: Path) -> None:
    written = np.array([[0.7, 0.2, 0.1], [0.1, 0.1, 0.8]], dtype=np.float32)
    _npy(tmp_path, written, written[:, ::-1])
    fp32, quantized = int8.read_outputs(
        tmp_path, rows=2, classes=_CLASSES, named=["emu", "dog", "cat"]
    )
    assert fp32.dtype == np.float64
    np.testing.assert_allclose(fp32, written[:, ::-1], rtol=1e-6)
    np.testing.assert_allclose(quantized, written, rtol=1e-6)


@pytest.mark.parametrize(
    ("fp32", "said"),
    [
        (np.full((3, 3), 1 / 3, dtype=np.float32), r"is \(3, 3\), not \(2, 3\)"),
        (np.full((2, 2), 0.5, dtype=np.float32), r"is \(2, 2\), not \(2, 3\)"),
        (np.array([[1, 0, 0], [0, 1, 0]], dtype=np.int64), "does not hold probabilities"),
        (np.array([[np.nan, 0.5, 0.5], [0.2, 0.3, 0.5]]), "not probabilities"),
        (np.array([[-0.1, 0.6, 0.5], [0.2, 0.3, 0.5]]), "not probabilities"),
        (np.array([[0.5, 0.6, 0.5], [0.2, 0.3, 0.5]]), "do not sum to 1"),
        (np.array(["a", "b"]), "does not hold probabilities"),
    ],
)
def test_outputs_that_are_garbage_are_refused(tmp_path: Path, fp32: Any, said: str) -> None:
    _npy(tmp_path, fp32, np.full((2, 3), 1 / 3, dtype=np.float32))
    with pytest.raises(ValueError, match=said):
        int8.read_outputs(tmp_path, rows=2, classes=_CLASSES, named=_CLASSES)


def test_an_output_file_that_is_not_an_array_is_refused(tmp_path: Path) -> None:
    (tmp_path / int8.FP32_NPY).write_bytes(b"\x93NUMPY garbage")
    np.save(tmp_path / int8.INT8_NPY, np.full((2, 3), 1 / 3))
    with pytest.raises(ValueError, match=r"fp32\.npy could not be read"):
        int8.read_outputs(tmp_path, rows=2, classes=_CLASSES, named=_CLASSES)
    np.save(tmp_path / int8.FP32_NPY, np.full((2, 3), 1 / 3))
    (tmp_path / int8.INT8_NPY).unlink()
    with pytest.raises(ValueError, match=r"int8\.npy could not be read"):
        int8.read_outputs(tmp_path, rows=2, classes=_CLASSES, named=_CLASSES)


def _torch_like(path: Path, saved: Any) -> Path:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(f"{path.stem}/data.pkl", pickle.dumps(saved, protocol=2))
        archive.writestr(f"{path.stem}/data/0", b"\0" * 64)
    return path


_OURS = {"format": 2, "precision": "int8", "quantization": {"scheme": net.INT8_SCHEME}}


def _copy_of(path: Path, source: Path) -> Path:
    """An int8 copy an earlier run made of `source`, read-only, which records its sha256
    as a real copy does."""
    made = {
        **_OURS,
        "quantization": {
            "scheme": net.INT8_SCHEME,
            "engine": "qnnpack",
            "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        },
    }
    _torch_like(path, {"iterate_model": made, "state_dict": {}}).chmod(0o444)
    return path


def test_only_an_int8_file_iterate_saved_reads_as_iterates(tmp_path: Path) -> None:
    ours = {"iterate_model": _OURS, "state_dict": {}}
    assert int8.written_by_iterate(_torch_like(tmp_path / "a.int8.pt", ours))
    fp32 = {"iterate_model": {"format": 1}, "state_dict": {}}
    assert not int8.written_by_iterate(_torch_like(tmp_path / "b.int8.pt", fp32))
    # A class may be named anything, so the word int8 alone is not the copy's mark.
    named = {"iterate_model": {"format": 1, "classes": ["int8", "fp32"]}, "state_dict": {}}
    assert not int8.written_by_iterate(_torch_like(tmp_path / "e.int8.pt", named))
    theirs = {"weights": {"precision": "int8"}}
    assert not int8.written_by_iterate(_torch_like(tmp_path / "c.int8.pt", theirs))
    (tmp_path / "d.int8.pt").write_bytes(b"not a zip")
    assert not int8.written_by_iterate(tmp_path / "d.int8.pt")
    assert not int8.written_by_iterate(tmp_path / "missing.int8.pt")
    (tmp_path / "link.int8.pt").symlink_to(tmp_path / "a.int8.pt")
    assert not int8.written_by_iterate(tmp_path / "link.int8.pt")


def test_a_stale_copy_goes_only_when_iterate_wrote_it(tmp_path: Path) -> None:
    ours = _torch_like(tmp_path / "pets.int8.pt", {"iterate_model": _OURS})
    ours.chmod(0o444)
    assert int8.remove_stale(ours)
    assert not ours.exists()
    theirs = tmp_path / "theirs.int8.pt"
    theirs.write_bytes(b"the user's own file")
    assert not int8.remove_stale(theirs)
    assert theirs.read_bytes() == b"the user's own file"
    assert not int8.remove_stale(tmp_path / "never.int8.pt")


def test_a_link_where_a_copy_would_be_is_never_followed_or_removed(tmp_path: Path) -> None:
    """A link the user made to a copy iterate wrote elsewhere, and one that points at
    nothing: neither is taken away, and the copy it points at keeps its read-only mode."""
    kept = tmp_path / "archive"
    kept.mkdir()
    target = _torch_like(kept / "pets.int8.pt", {"iterate_model": _OURS})
    target.chmod(0o444)
    link, dangling = tmp_path / "pets.int8.pt", tmp_path / "cats.int8.pt"
    link.symlink_to(target)
    dangling.symlink_to(tmp_path / "gone.int8.pt")
    for path in (link, dangling):
        assert not int8.remove_stale(path)
        assert int8.clear_stale(path, writing=path.with_name(path.name[:4] + ".pt")) == ()
        assert path.is_symlink()
    assert target.stat().st_mode & 0o777 == 0o444


def test_a_copy_goes_before_the_network_it_was_made_from_is_replaced(tmp_path: Path) -> None:
    fp32 = tmp_path / "pets.pt"
    fp32.write_bytes(b"the network an earlier run saved")
    copy = _copy_of(tmp_path / "pets.int8.pt", fp32)
    assert int8.clear_stale(copy, writing=fp32) == (
        f"removed {copy}: the int8 copy an earlier run made of the network this run replaced",
    )
    assert not copy.exists()
    assert fp32.exists()


def test_a_copy_whose_network_is_gone_goes_and_says_so(tmp_path: Path) -> None:
    gone = tmp_path / "pets.pt"
    gone.write_bytes(b"a network no longer there")
    copy = _copy_of(tmp_path / "pets.int8.pt", gone)
    gone.unlink()
    assert int8.clear_stale(copy, writing=tmp_path / "pets.pt") == (
        f"removed {copy}: the int8 copy an earlier run made of a network no longer beside it",
    )
    assert not copy.exists()


def test_the_copy_of_another_network_under_the_same_stem_stays(tmp_path: Path) -> None:
    """--output pets.pth, then a run that writes pets.pt: both name their copy
    pets.int8.pt, and pets.pth is still there, unchanged."""
    other = tmp_path / "pets.pth"
    other.write_bytes(b"the network the copy was made from")
    (tmp_path / "pets.pt").write_bytes(b"the network this run replaces")
    copy = _copy_of(tmp_path / "pets.int8.pt", other)
    before = copy.read_bytes()
    assert int8.clear_stale(copy, writing=tmp_path / "pets.pt") == ()
    assert copy.read_bytes() == before
    assert int8._refused_at(copy, tmp_path / "pets.pt") == (
        f"{copy} is the int8 copy of {other}, which this run did not replace"
    )


def test_a_link_to_the_network_this_run_replaces_does_not_keep_its_old_copy(
    tmp_path: Path,
) -> None:
    """pets.pth is a link to pets.pt, the file this run replaces: once the new network
    lands both names hold it, so the old network's copy goes."""
    fp32 = tmp_path / "pets.pt"
    fp32.write_bytes(b"the network an earlier run saved")
    (tmp_path / "pets.pth").symlink_to(fp32.name)
    copy = _copy_of(tmp_path / "pets.int8.pt", fp32)
    assert int8.clear_stale(copy, writing=fp32) == (
        f"removed {copy}: the int8 copy an earlier run made of the network this run replaced",
    )
    assert not copy.exists()


def test_the_copy_of_the_file_a_link_at_the_output_points_to_stays(tmp_path: Path) -> None:
    """--output pets.pt is a link to pets.pth, whose copy an earlier run made. Delivery
    replaces the link and leaves pets.pth as it was, so its copy stays."""
    owner = tmp_path / "pets.pth"
    owner.write_bytes(b"the network an earlier run saved")
    writing = tmp_path / "pets.pt"
    writing.symlink_to(owner.name)
    copy = _copy_of(tmp_path / "pets.int8.pt", owner)
    assert int8.clear_stale(copy, writing=writing) == ()
    assert copy.exists()


def test_the_name_this_run_writes_in_another_case_is_the_network_it_replaces(
    tmp_path: Path,
) -> None:
    """On a volume that ignores case, --output pets.PT is the pets.pt an earlier run made
    its copy of."""
    fp32 = tmp_path / "pets.pt"
    fp32.write_bytes(b"the network an earlier run saved")
    if not (tmp_path / "PETS.PT").exists():
        pytest.skip("this volume tells names apart by case")
    copy = _copy_of(tmp_path / "pets.int8.pt", fp32)
    writing = tmp_path / "pets.PT"
    assert int8.copy_path(writing) == copy
    assert int8.clear_stale(copy, writing=writing) == (
        f"removed {copy}: the int8 copy an earlier run made of the network this run replaced",
    )
    assert not copy.exists()


@pytest.mark.parametrize(
    ("fp32", "copy"),
    [
        ("run/best_model.pt", "run/best_model.int8.pt"),
        ("models/pets.pt", "models/pets.int8.pt"),
        ("models/pets", "models/pets.int8.pt"),
        ("models/pets.model", "models/pets.int8.pt"),
    ],
)
def test_the_copy_sits_beside_the_fp32_file_under_its_stem(
    tmp_path: Path, fp32: str, copy: str
) -> None:
    assert int8.copy_path(tmp_path / fp32) == tmp_path / copy


# ─── the step, up to where a child would start ───


def _step(holdout: int = 10, **changes: Any) -> int8.Step:
    train = [f"/cache/d/t{i:04d}" for i in range(40)]
    dataset = SimpleNamespace(
        train_features=pd.DataFrame({"image": train}),
        test_features=pd.DataFrame({"image": [f"/cache/d/h{i:05d}" for i in range(holdout)]}),
        train_target=pd.Series(["a", "b"] * 20),
        n_test=holdout,
        seed=42,
    )
    meta = {"task": "classification", "classes": ["a", "b"], "image_column": "image", "seed": 42}
    return int8.Step(dataset=dataset, meta={**meta, **changes.pop("meta", {})}, **changes)


def _made(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    step: int8.Step,
    recipe: dict[str, Any],
    **made: Any,
) -> tuple[int8.Outcome, list[str]]:
    def no_child() -> list[str]:
        raise AssertionError("no child may start")

    monkeypatch.setattr(int8, "_child_prefix", no_child)
    fp32 = tmp_path / "best_model.pt"
    fp32.write_bytes(b"weights")
    said: list[str] = []
    outcome = int8.make(
        fp32, recipe, step=step, metric="accuracy", recorded=0.9, say=said.append, **made
    )
    assert outcome.path is None
    assert not (tmp_path / "best_model.int8.pt").exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["best_model.pt"]
    return outcome, said


_RESNET = {"backbone": "resnet18", "image_size": 224, "epochs": 3}


@pytest.mark.parametrize(
    ("step", "torch", "why"),
    [
        (
            _step(meta={"task": "regression", "classes": None}),
            True,
            "an int8 copy of a number model is not judged in v0.7",
        ),
        (_step(compute="e2b"), True, "an e2b run has no torch on this machine to make it with"),
        (_step(), False, "torch is not installed in this Python, and the int8 step needs it"),
    ],
)
def test_a_number_model_an_e2b_run_and_a_host_with_no_torch_get_one_line_and_no_child(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, step: int8.Step, torch: bool, why: str
) -> None:
    monkeypatch.setattr(int8, "torch_here", lambda: torch)
    outcome, said = _made(tmp_path, monkeypatch, step, _RESNET)
    assert said == []
    assert outcome.lines == (f"int8 copy skipped: {why}",)
    assert outcome.block == {"kept": False, "skipped": True, "why": why, "artifact_path": None}


def test_a_step_that_would_run_past_until_or_the_cap_is_skipped_before_the_child(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(int8, "torch_here", lambda: True)
    soon = _step(deadline=time.monotonic() + 5)
    outcome, said = _made(tmp_path, monkeypatch, soon, _RESNET)
    assert said == []
    (line,) = outcome.lines
    assert line.startswith("int8 copy skipped: it would take about ")
    assert ", and --until ends in about " in line

    passed = _step(deadline=time.monotonic() - 1)
    outcome, _ = _made(tmp_path, monkeypatch, passed, _RESNET)
    assert outcome.lines[0].endswith("on the CPU, and --until has passed")

    large = _step(holdout=20_000)
    outcome, said = _made(tmp_path, monkeypatch, large, {**_RESNET, "backbone": "resnet50"})
    assert said == []
    assert outcome.lines[0].endswith("on the CPU, over the 10-minute cap")
    assert outcome.block is not None
    assert outcome.block["skipped"] is True


@pytest.mark.parametrize("brk", ["\n", "\r", "\x0c", "\u2028"])
def test_a_path_the_childs_list_would_split_is_skipped_before_the_child(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, brk: str
) -> None:
    monkeypatch.setattr(int8, "torch_here", lambda: True)
    step = _step()
    held = list(step.dataset.test_features["image"])
    held[3] = f"/cache/d/odd{brk}name"
    step.dataset.test_features = pd.DataFrame({"image": held})
    outcome, said = _made(tmp_path, monkeypatch, step, _RESNET)
    assert said == []
    assert outcome.lines == (
        "int8 copy skipped: an image path holds a line break, which the child's lists cannot carry",
    )


def test_an_own_network_or_a_step_turned_off_is_silent_and_writes_no_block(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(int8, "torch_here", lambda: True)
    own, said = _made(tmp_path, monkeypatch, _step(), {"model": "timm-vit", "image_size": 224})
    assert (own, said) == (int8.Outcome(), [])
    off, said = _made(tmp_path, monkeypatch, _step(on=False), _RESNET)
    assert (off, said) == (int8.Outcome(), [])


# ─── a copy whose score holds is held to the bars of the run too ───


def _held(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, copy: tuple[int, int], *bars: evals.Bar
) -> int8.Outcome:
    """The step on photos of 60 cracks and 440 sound walls. The network finds 55 and 420 of them,
    its copy as many as ``copy`` has."""
    walls = {"crack": 120, "sound": 880}
    judge = evals.Judge(evals.Evals("accuracy", bars), fx.album("walls", walls))
    classes = [*walls]
    meta = {"task": "classification", "classes": classes, "image_column": "image", "seed": 42}
    data = fx.photos_of(walls, {label: many // 2 for label, many in walls.items()})
    nth = data.test_target.groupby(data.test_target.to_numpy()).cumcount()

    def sure(*finds: int) -> np.ndarray:
        right = nth < data.test_target.map(dict(zip(classes, finds, strict=True)))
        crack = np.asarray(right == (data.test_target == "crack"))
        return np.where(crack[:, None], [0.9, 0.1], [0.1, 0.9])

    fp32 = tmp_path / "best_model.pt"
    fp32.write_bytes(b"weights" * 100)

    def run(plan: Any, fp32: Path, work: Path, step: int8.Step) -> tuple[Any, ...]:
        (work / "out").mkdir()
        (work / "out" / int8.MODEL_FILE).write_bytes(b"small")
        return _status(classes=classes), sure(55, 420), sure(*copy)

    monkeypatch.setattr(int8, "torch_here", lambda: True)
    monkeypatch.setattr(int8, "_run", run)
    monkeypatch.setattr(int8, "written_by_iterate", lambda path: True)
    step = int8.Step(dataset=data, meta=meta, breaks=judge.breaks)
    return int8.make(
        fp32, _RESNET, step=step, metric="accuracy", recorded=None, say=lambda line: None
    )


_AS_GOOD = "accuracy 0.9500 on the CPU, the same as fp32's 0.9500 (one image of 500 is 0.0020)"


@pytest.mark.parametrize(
    ("copy", "bars", "says"),
    [
        ((45, 430), [], None),
        ((52, 423), [evals.Bar("crack")], None),
        (
            (45, 430),
            [evals.Bar("sound"), evals.Bar("crack")],
            f"{_AS_GOOD}, but it finds 45 of the 60 with label = crack, fp32 55",
        ),
        ((54, 421), [evals.Bar("crack", floor=0.9, by="you")], None),
        (
            (53, 422),
            [evals.Bar("crack", floor=0.9, by="you")],
            f"{_AS_GOOD}, but it finds 53 of the 60 with label = crack, under the 90 of 100 you"
            " asked for",
        ),
        (
            (20, 440),
            [evals.Bar("crack")],
            "accuracy 0.9200 on the CPU, 0.0300 under fp32's 0.9500 (one image of 500 is 0.0020),"
            " more than the 0.0100 allowed (one point, the most allowed)",
        ),
    ],
    ids=[
        *("no bar", "a small loss", "clearly fewer", "your number, reached", "your number, missed"),
        "its score is reason enough",
    ],
)
def test_a_copy_that_breaks_a_bar_is_not_kept_and_the_line_says_which(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    copy: tuple[int, int],
    bars: list[evals.Bar],
    says: str | None,
) -> None:
    """The base of this run is not known here: the copy is held against its own network."""
    outcome = _held(tmp_path, monkeypatch, copy, *bars)
    assert outcome.block is not None
    assert (outcome.path is not None, outcome.block["kept"]) == (says is None, says is None)
    assert (tmp_path / "best_model.int8.pt").exists() == (says is None)
    if says is not None:
        assert outcome.lines == (f"int8 copy not kept: {says}",)
        assert outcome.block["why"] == says


# ─── a run stopped or killed while the step runs ───

_SIGNALS = (signal.SIGINT, signal.SIGTERM, getattr(signal, "SIGHUP", signal.SIGTERM))
posix = pytest.mark.skipif(not hasattr(signal, "SIGHUP"), reason="POSIX signals")

_SLEEPING_CHILD = """
import sys, time
from pathlib import Path

Path(sys.argv[1]).write_text("running")
time.sleep(60)
"""


@pytest.fixture
def handlers() -> Iterator[None]:
    """What a test sets for the three signals is put back after it."""
    before = {sig: signal.getsignal(sig) for sig in _SIGNALS}
    yield
    for sig, handler in before.items():
        signal.signal(sig, handler)


def _sleeping_child(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A child that says it runs, then sleeps, on a host that has torch; returns the file
    it writes once it runs."""
    script = tmp_path / "sleeper.py"
    script.write_text(_SLEEPING_CHILD, encoding="utf-8")
    running = tmp_path / "running"
    monkeypatch.setattr(int8, "torch_here", lambda: True)
    monkeypatch.setattr(int8, "_child_prefix", lambda: [sys.executable, str(script), str(running)])
    return running


def _press_once(running: Path) -> threading.Thread:
    """A Ctrl-C at this process once the child runs, as a terminal sends it."""

    def press() -> None:
        until = time.monotonic() + 60
        while not running.exists() and time.monotonic() < until:
            time.sleep(0.02)
        if running.exists():
            time.sleep(0.1)
            os.kill(os.getpid(), signal.SIGINT)

    pressing = threading.Thread(target=press, daemon=True)
    pressing.start()
    return pressing


def _weights(tmp_path: Path) -> Path:
    fp32 = tmp_path / "best_model.pt"
    fp32.write_bytes(b"weights")
    return fp32


@posix
def test_the_step_catches_the_signals_that_would_act_and_leaves_an_ignored_one_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, handlers: None
) -> None:
    seen: dict[int, Any] = {}

    def child(argv: list[str], **kw: Any) -> int:
        seen.update({sig: signal.getsignal(sig) for sig in _SIGNALS})
        raise int8._NotMadeError("no child here")

    monkeypatch.setattr(int8, "_child", child)
    monkeypatch.setattr(int8, "torch_here", lambda: True)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    run_handler = signal.getsignal(signal.SIGINT)
    outcome = int8.make(
        _weights(tmp_path), _RESNET, step=_step(), metric="accuracy", recorded=0.9, say=print
    )
    assert outcome.lines == ("int8 copy not made: no child here",)
    assert seen[signal.SIGINT] is int8._caught
    assert seen[signal.SIGTERM] is int8._caught
    assert seen[signal.SIGHUP] == signal.SIG_IGN
    after = {sig: signal.getsignal(sig) for sig in _SIGNALS}
    assert after == {
        signal.SIGINT: run_handler,
        signal.SIGTERM: signal.SIG_DFL,
        signal.SIGHUP: signal.SIG_IGN,
    }


@posix
def test_a_ctrl_c_the_run_ignores_stays_ignored_through_the_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, handlers: None
) -> None:
    """`nohup iterate run ... &` from a script starts with Ctrl-C ignored. A SIGINT sent to
    the run's group then stops neither the run nor its int8 step."""
    seen: dict[str, Any] = {}

    def child(argv: list[str], **kw: Any) -> int:
        seen["handler"] = signal.getsignal(signal.SIGINT)
        signal.raise_signal(signal.SIGINT)
        raise int8._NotMadeError("no child here")

    monkeypatch.setattr(int8, "_child", child)
    monkeypatch.setattr(int8, "torch_here", lambda: True)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        outcome = int8.make(
            _weights(tmp_path), _RESNET, step=_step(), metric="accuracy", recorded=0.9, say=print
        )
    except KeyboardInterrupt:
        pytest.fail("an ignored Ctrl-C reached the step")
    assert seen["handler"] == signal.SIG_IGN
    assert outcome.lines == ("int8 copy not made: no child here",)
    assert signal.getsignal(signal.SIGINT) == signal.SIG_IGN


def test_a_stop_typed_before_the_step_starts_means_it_never_starts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The stop finds no step running. One that begins after it makes no temp folder and
    starts no child, and says that it was stopped by hand."""
    monkeypatch.setattr(int8, "torch_here", lambda: True)
    assert int8.stop_by_hand() is False
    recorded: list[Any] = []
    removed = ("removed an earlier copy",)
    outcome, said = _made(
        tmp_path, monkeypatch, _step(), _RESNET, removed=removed, record=recorded.append
    )
    assert said == [int8.STOPPED]
    block = int8._skipped_block(int8.BY_HAND)
    assert recorded == [block]
    assert outcome == int8.Outcome(block, (int8.STOPPED, *removed))


def test_a_stop_asked_for_on_the_thread_that_holds_the_lock_does_not_hang() -> None:
    """The run's own Ctrl-C handler runs on the main thread, which may hold the step's
    lock at that moment, and asks the step to stop."""
    answered: list[bool] = []

    def ask() -> None:
        with int8._LOCK:
            answered.append(int8.stop_by_hand())

    asking = threading.Thread(target=ask, daemon=True)
    asking.start()
    asking.join(timeout=10)
    assert answered == [False]


@posix
def test_a_ctrl_c_as_the_temp_folder_is_made_starts_no_child_and_leaves_no_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, handlers: None
) -> None:
    _sleeping_child(tmp_path, monkeypatch)
    started: list[Any] = []

    def popen(*args: Any, **kwargs: Any) -> None:
        started.append(args)
        raise AssertionError("no child may start")

    monkeypatch.setattr(subprocess, "Popen", popen)
    real_mkdtemp = tempfile.mkdtemp

    def made_then_pressed(*args: Any, **kwargs: Any) -> str:
        made = real_mkdtemp(*args, **kwargs)
        if kwargs.get("prefix") == ".iterate-int8-":
            signal.raise_signal(signal.SIGINT)
        return made

    monkeypatch.setattr(tempfile, "mkdtemp", made_then_pressed)
    said: list[str] = []
    try:
        outcome = int8.make(
            _weights(tmp_path),
            _RESNET,
            step=_step(),
            metric="accuracy",
            recorded=0.9,
            say=said.append,
        )
    except KeyboardInterrupt:
        pytest.fail("the Ctrl-C left the step")
    assert started == []
    assert outcome.lines == (int8.STOPPED,)
    assert said[-1] == int8.STOPPED
    assert not list(tmp_path.glob(".iterate-int8-*"))


@posix
@pytest.mark.parametrize("how", ["Ctrl-C", "typed stop"])
def test_a_stop_while_the_copy_is_judged_leaves_no_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, handlers: None, how: str
) -> None:
    """The child has finished and the copy would be kept: the stop is acted on at the
    check before the copy is placed, so none is, and it counts as the run's press."""
    monkeypatch.setattr(int8, "torch_here", lambda: True)

    def run(plan: Any, fp32: Path, work: Path, step: int8.Step) -> Any:
        (work / "out").mkdir()
        _torch_like(work / "out" / int8.MODEL_FILE, {"iterate_model": _OURS})
        rows = np.full((len(plan.holdout), 2), 0.5)
        return _status(classes=["a", "b"]), rows, rows

    def scored(*args: Any, **kwargs: Any) -> dict[str, float]:
        if how == "Ctrl-C":
            signal.raise_signal(signal.SIGINT)
        else:
            assert int8.stop_by_hand() is True
        return {"accuracy": 0.9}

    monkeypatch.setattr(int8, "_run", run)
    monkeypatch.setattr(int8, "_scored", scored)
    fp32 = tmp_path / "best_model.pt"
    fp32.write_bytes(b"w" * 4096)
    counted: list[int] = []
    outcome = int8.make(
        fp32,
        _RESNET,
        step=_step(on_stop=lambda: counted.append(1)),
        metric="accuracy",
        recorded=0.9,
        say=print,
    )
    assert outcome.lines == (int8.STOPPED,)
    assert counted == [1]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["best_model.pt"]


@posix
def test_a_ctrl_c_as_the_child_starts_ends_it_before_the_step_does(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, handlers: None
) -> None:
    """The press lands after the fork and before the step holds the child: the child is
    stopped once the step has it, and nothing is left running."""
    _sleeping_child(tmp_path, monkeypatch)
    started: list[subprocess.Popen[bytes]] = []
    real_popen = subprocess.Popen

    def popen(*args: Any, **kwargs: Any) -> subprocess.Popen[bytes]:
        proc: subprocess.Popen[bytes] = real_popen(*args, **kwargs)
        started.append(proc)
        signal.raise_signal(signal.SIGINT)
        return proc

    monkeypatch.setattr(subprocess, "Popen", popen)
    try:
        try:
            outcome = int8.make(
                _weights(tmp_path),
                _RESNET,
                step=_step(),
                metric="accuracy",
                recorded=0.9,
                say=print,
            )
        except KeyboardInterrupt:
            pytest.fail("the Ctrl-C left the step")
        (child,) = started
        assert child.poll() is not None, "the child was left running"
    finally:
        for proc in started:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
    assert outcome.lines == (int8.STOPPED,)
    assert not list(tmp_path.glob(".iterate-int8-*"))


@posix
def test_more_ctrl_cs_while_the_step_stops_never_leave_it_and_its_folder_goes_whole(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, handlers: None
) -> None:
    """The first press stops the child. A second lands as the step says it stopped, and a
    third as it takes its temp folder away: none of them leaves the step, the press is
    counted once, and the folder goes whole."""
    running = _sleeping_child(tmp_path, monkeypatch)
    real_rmtree = shutil.rmtree

    def rmtree(path: Any, *args: Any, **kwargs: Any) -> None:
        if ".iterate-int8-" in str(path):
            signal.raise_signal(signal.SIGINT)
        real_rmtree(path, *args, **kwargs)

    monkeypatch.setattr(shutil, "rmtree", rmtree)
    said: list[str] = []
    counted: list[int] = []

    def say(line: str) -> None:
        said.append(line)
        if line == int8.STOPPED:
            signal.raise_signal(signal.SIGINT)

    pressing = _press_once(running)
    try:
        outcome = int8.make(
            _weights(tmp_path),
            _RESNET,
            step=_step(on_stop=lambda: counted.append(1)),
            metric="accuracy",
            recorded=0.9,
            say=say,
        )
    except KeyboardInterrupt:
        pytest.fail("a second Ctrl-C left the step")
    pressing.join(timeout=10)
    assert outcome.lines == (int8.STOPPED,)
    assert said[-1] == int8.STOPPED
    assert counted == [1]
    assert not list(tmp_path.glob(".iterate-int8-*"))


@posix
def test_a_press_the_moment_the_runs_ctrl_c_handler_is_back_finds_the_steps_press_counted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, handlers: None
) -> None:
    """A press after the step's last check, here while best.json is written, is counted as
    the run's before the run's own handler is back, so a press right after that is the
    run's second, which on a terminal quits now with the scoreboard."""
    presses: list[int] = []
    counted_at_press: list[int] = []
    signal.signal(signal.SIGINT, lambda signum, frame: counted_at_press.append(len(presses)))
    real_restore = int8._restore

    def restore(handlers: Any) -> None:
        real_restore(handlers)
        if signal.SIGINT in handlers:
            signal.raise_signal(signal.SIGINT)

    monkeypatch.setattr(int8, "_restore", restore)
    outcome = int8.make(
        _weights(tmp_path),
        {"backbone": "convnext_tiny", "image_size": 64},
        step=_step(on_stop=lambda: presses.append(1)),
        metric="accuracy",
        recorded=0.9,
        say=lambda line: None,
        record=lambda block: signal.raise_signal(signal.SIGINT),
    )
    assert outcome.block is not None
    assert outcome.block["skipped"]
    assert presses == [1]
    assert counted_at_press == [1]


def _raise_as_ctrl_c_goes_back(monkeypatch: pytest.MonkeyPatch) -> None:
    """A Ctrl-C that lands the moment the step starts to put Ctrl-C's handler back."""
    real_restore = int8._restore

    def restore(handlers: Any) -> None:
        if signal.SIGINT in handlers:
            signal.raise_signal(signal.SIGINT)
        real_restore(handlers)

    monkeypatch.setattr(int8, "_restore", restore)


@posix
def test_a_ctrl_c_left_at_its_default_is_a_kill_even_as_its_handler_goes_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, handlers: None
) -> None:
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    _raise_as_ctrl_c_goes_back(monkeypatch)
    outcome = int8.make(
        _weights(tmp_path),
        {"backbone": "convnext_tiny", "image_size": 64},
        step=_step(),
        metric="accuracy",
        recorded=0.9,
        say=lambda line: None,
    )
    assert outcome.killed_by == signal.SIGINT


@posix
def test_a_press_as_the_runs_ctrl_c_handler_goes_back_is_counted_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, handlers: None
) -> None:
    presses: list[int] = []
    reached_the_run: list[int] = []
    signal.signal(signal.SIGINT, lambda signum, frame: reached_the_run.append(1))
    _raise_as_ctrl_c_goes_back(monkeypatch)
    outcome = int8.make(
        _weights(tmp_path),
        {"backbone": "convnext_tiny", "image_size": 64},
        step=_step(on_stop=lambda: presses.append(1)),
        metric="accuracy",
        recorded=0.9,
        say=lambda line: None,
    )
    assert outcome.killed_by is None
    assert presses == [1]
    assert reached_the_run == []


_KILLED_HOST = """
import os, signal, subprocess, sys, threading, time
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from iterate.deliver import int8

root, child, when = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
int8.torch_here = lambda: True
int8._child_prefix = lambda: [sys.executable, child, str(root / "running")]
real_popen = subprocess.Popen


def popen(*args, **kwargs):
    proc = real_popen(*args, **kwargs)
    part = root / "child.pid.part"
    part.write_text(str(proc.pid))
    part.replace(root / "child.pid")
    if when == "starting":
        os.kill(os.getpid(), signal.SIGTERM)
    return proc


def kill_once_the_child_runs():
    while not (root / "running").exists():
        time.sleep(0.02)
    os.kill(os.getpid(), signal.SIGTERM)


subprocess.Popen = popen
if when == "running":
    threading.Thread(target=kill_once_the_child_runs, daemon=True).start()
images = SimpleNamespace(
    train_features=pd.DataFrame({"image": [f"/d/t{i}" for i in range(8)]}),
    test_features=pd.DataFrame({"image": [f"/d/h{i}" for i in range(4)]}),
    train_target=pd.Series(["a", "b"] * 4),
)
meta = {"task": "classification", "classes": ["a", "b"], "image_column": "image", "seed": 1}
fp32 = root / "pets.pt"
fp32.write_bytes(b"w" * 4096)
step = int8.Step(dataset=images, meta=meta)
recipe = {"backbone": "resnet18", "image_size": 64}
outcome = int8.make(fp32, recipe, step=step, metric="accuracy", recorded=0.9, say=print)
print(f"killed by {outcome.killed_by}", flush=True)
if outcome.killed_by is not None:
    int8.resend(outcome.killed_by)
print("the run went on")
"""


@posix
@pytest.mark.parametrize("when", ["running", "starting"])
def test_a_run_killed_during_the_step_stops_the_child_then_ends_by_the_signal(
    tmp_path: Path, when: str
) -> None:
    """SIGTERM, or the SIGHUP of a terminal closing, reaches the run and not its child,
    which sits in a process group of its own: while the child runs, and in the moment it
    starts, before the step holds it."""
    (tmp_path / "host.py").write_text(_KILLED_HOST, encoding="utf-8")
    (tmp_path / "child.py").write_text(_SLEEPING_CHILD, encoding="utf-8")
    pid_file = tmp_path / "child.pid"
    try:
        run = subprocess.run(
            [
                sys.executable,
                str(tmp_path / "host.py"),
                str(tmp_path),
                str(tmp_path / "child.py"),
                when,
            ],
            capture_output=True,
            text=True,
            timeout=120,
        )
    finally:
        alive = False
        if pid_file.exists():
            pid = int(pid_file.read_text())
            time.sleep(0.2)
            try:
                os.kill(pid, 0)
                alive = True
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    assert run.returncode == -signal.SIGTERM, run.stderr[-800:]
    assert "int8 copy skipped: stopped by SIGTERM" in run.stdout
    assert f"killed by {int(signal.SIGTERM)}" in run.stdout
    assert "the run went on" not in run.stdout
    assert pid_file.exists()
    assert not alive
    assert not list(tmp_path.glob(".iterate-int8-*"))


_DEFAULT_CTRL_C_HOST = """
import signal, subprocess, sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from iterate.deliver import int8

root = Path(sys.argv[1])
int8.torch_here = lambda: True
started = []
subprocess.Popen = lambda *args, **kwargs: started.append(args)


def say(line):
    print(line, flush=True)
    if line.startswith("making an int8 copy"):
        signal.raise_signal(signal.SIGINT)


signal.signal(signal.SIGINT, signal.SIG_DFL)
images = SimpleNamespace(
    train_features=pd.DataFrame({"image": [f"/d/t{i}" for i in range(8)]}),
    test_features=pd.DataFrame({"image": [f"/d/h{i}" for i in range(4)]}),
    train_target=pd.Series(["a", "b"] * 4),
)
meta = {"task": "classification", "classes": ["a", "b"], "image_column": "image", "seed": 1}
fp32 = root / "pets.pt"
fp32.write_bytes(b"w" * 4096)
step = int8.Step(dataset=images, meta=meta)
recipe = {"backbone": "resnet18", "image_size": 64}
outcome = int8.make(fp32, recipe, step=step, metric="accuracy", recorded=0.9, say=say)
print(f"started {len(started)}; Ctrl-C now {signal.getsignal(signal.SIGINT)!r}", flush=True)
int8.resend(outcome.killed_by)
print("the run went on")
"""


@posix
def test_a_ctrl_c_left_at_its_default_ends_the_run_once_the_step_has_cleaned_up(
    tmp_path: Path,
) -> None:
    """With Ctrl-C at its default action, a press ends the run wherever it lands. During
    the step it stops the step first, as SIGTERM does, then ends the run by itself."""
    (tmp_path / "host.py").write_text(_DEFAULT_CTRL_C_HOST, encoding="utf-8")
    run = subprocess.run(
        [sys.executable, str(tmp_path / "host.py"), str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert run.returncode == -signal.SIGINT, run.stderr[-800:]
    assert "int8 copy skipped: stopped by SIGINT" in run.stdout
    assert "started 0; Ctrl-C now <Handlers.SIG_DFL: 0>" in run.stdout
    assert "the run went on" not in run.stdout
    assert not list(tmp_path.glob(".iterate-int8-*"))
