"""The fixed training sample every prompt variant is ranked on, and the second chunk the
top 2 are checked on.

`slice_order` puts the training rows in one seeded order whose every prefix holds each
label within one record of its share, so the base sample, the check rows and the
few-shot pool are all cuts of it. `close_call` is kept for the replay only: nothing in a
session decides by it. Stdlib only: the kernel preamble and the host both import it.
"""

from __future__ import annotations

import hashlib
import heapq
import math
import random
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Sequence

    import pandas as pd

SAMPLE_RECORDS = 100
STEP = 100
MIN_PER_LABEL = 5
BASE_FRACTION = 0.10
BOOTSTRAP_DRAWS = 1000
BAND = 0.90
DEFAULT_SEED = 42
REGRESSION_BANDS = 5
LABEL_SHARE_POINTS = 2.0
LENGTH_DRIFT = 0.10
MISSING_POINTS = 2.0

Verdict = Literal["worse", "better", "close", "same"]

_NAN_STRATUM = "nan"


def base_floor(n_train: int) -> int:
    """The fewest records every prompt is ranked on: SAMPLE_RECORDS or 10% of the
    training rows, whichever is more, never more than there are."""
    return min(n_train, max(SAMPLE_RECORDS, math.ceil(BASE_FRACTION * n_train)))


def check_size(base: int, n_train: int) -> int:
    """The rows the top 2 are compared on: the base sample and the next chunk of the
    same size, never more than there are."""
    return min(n_train, 2 * base)


def _strata(target: Sequence[object], kind: str) -> list[str]:
    if kind == "classification":
        return [str(value) for value in target]
    if kind != "regression":
        return [""] * len(target)
    numbers: list[tuple[float, int]] = []
    names = [_NAN_STRATUM] * len(target)
    for pos, value in enumerate(target):
        try:
            number = float(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            continue
        if not math.isnan(number):
            numbers.append((number, pos))
    numbers.sort()
    for rank, (_, pos) in enumerate(numbers):
        names[pos] = f"band {rank * REGRESSION_BANDS // len(numbers)}"
    return names


def _digest(seed: int, stratum: str, pos: int) -> bytes:
    return hashlib.sha256(f"{seed}|{stratum}|{pos}".encode()).digest()


def slice_order(target: Sequence[object], *, kind: str, seed: int = DEFAULT_SEED) -> list[int]:
    """Positions 0..n-1 in an order where every prefix holds each stratum within one
    record of its share.

    Strata: the label for classification, five rank bands of the number for regression
    (a missing or unreadable number is its own stratum), one stratum otherwise. A
    stratum's members go in sha256(seed|stratum|pos) order. The strata interleave
    earliest deadline first: the k-th member of a stratum of n_s out of n may go from
    position floor((k-1)n/n_s)+1 and must go by ceil(k n/n_s), ties broken by digest.
    """
    names = _strata(target, kind)
    total = len(names)
    members: dict[str, list[tuple[bytes, int]]] = {}
    for pos, name in enumerate(names):
        members.setdefault(name, []).append((_digest(seed, name, pos), pos))
    queues = [sorted(group) for group in members.values()]
    taken = [0] * len(queues)

    def window(index: int) -> tuple[int, int]:
        size, k = len(queues[index]), taken[index] + 1
        return (k - 1) * total // size + 1, -(-k * total // size)

    waiting = [(window(i)[0], queue[0][0], i) for i, queue in enumerate(queues)]
    heapq.heapify(waiting)
    ready: list[tuple[int, bytes, int]] = []
    order: list[int] = []
    for position in range(1, total + 1):
        while waiting and waiting[0][0] <= position:
            _, digest, index = heapq.heappop(waiting)
            heapq.heappush(ready, (window(index)[1], digest, index))
        _, _, index = heapq.heappop(ready)
        order.append(queues[index][taken[index]][1])
        taken[index] += 1
        if taken[index] < len(queues[index]):
            start = window(index)[0]
            heapq.heappush(waiting, (start, queues[index][taken[index]][0], index))
    return order


def _label_counts(order: Sequence[int], target: Sequence[object], size: int) -> dict[str, int]:
    counts = dict.fromkeys((str(value) for value in target), 0)
    for pos in order[:size]:
        counts[str(target[pos])] += 1
    return counts


def base_size(
    order: Sequence[int], target: Sequence[object], *, kind: str, floor: int | None = None
) -> int:
    """How many records of `order` every variant is ranked on.

    At least `floor` (by default `base_floor` of the rows), and for labels grown until it
    holds MIN_PER_LABEL of every label (or all of a smaller label). Never more than the
    rows.
    """
    least = min(len(order), base_floor(len(order)) if floor is None else floor)
    if kind != "classification":
        return least
    totals = _label_counts(order, target, len(order))
    need = {label: min(MIN_PER_LABEL, rows) for label, rows in totals.items()}
    seen = dict.fromkeys(need, 0)
    short = sum(1 for wanted in need.values() if wanted)
    size = 0
    for pos in order:
        if not short:
            break
        size += 1
        label = str(target[pos])
        seen[label] += 1
        if seen[label] == need[label]:
            short -= 1
    return max(least, size)


def short_labels(
    order: Sequence[int], target: Sequence[object], size: int, *, kind: str
) -> list[str]:
    """Labels with fewer than MIN_PER_LABEL records in the first `size`, when the
    training rows hold more of them."""
    if kind != "classification":
        return []
    totals = _label_counts(order, target, len(order))
    held = _label_counts(order, target, size)
    return sorted(label for label, rows in totals.items() if held[label] < min(MIN_PER_LABEL, rows))


@dataclass(frozen=True)
class SampleCheck:
    line: str
    warnings: tuple[str, ...]


def _figure(value: float) -> str:
    return f"{round(value, 1):g}"


def check_sample(
    sample: pd.DataFrame, train: pd.DataFrame, *, target: str, kind: str
) -> SampleCheck:
    """Compare the sample with the training rows it was drawn from. No model calls."""
    parts = [f"sample check: {len(sample)} of {len(train)} training rows"]
    if not len(sample) or not len(train):
        return SampleCheck("; ".join(parts), ("the sample or the training rows are empty",))
    warnings: list[str] = []
    if kind == "classification" and target in sample.columns and target in train.columns:
        in_sample = sample[target].astype(str).value_counts(normalize=True) * 100
        in_train = train[target].astype(str).value_counts(normalize=True) * 100
        labels = in_train.index.union(in_sample.index)
        in_sample = in_sample.reindex(labels, fill_value=0.0)
        in_train = in_train.reindex(labels, fill_value=0.0)
        gaps = (in_sample - in_train).abs()
        worst, gap = gaps.idxmax(), float(gaps.max())
        unit = "point" if _figure(gap) == "1" else "points"
        parts.append(f"label shares within {_figure(gap)} {unit}")
        if gap > LABEL_SHARE_POINTS:
            warnings.append(
                f"label {worst!r} is {_figure(in_sample[worst])}% of the sample "
                f"and {_figure(in_train[worst])}% of the training rows"
            )
    features = [column for column in train.columns if column != target]
    lengths = [
        frame.reindex(columns=features).astype(str).apply(lambda col: col.str.len()).sum(axis=1)
        for frame in (sample, train)
    ]
    medians = [float(length.median()) for length in lengths]
    parts.append(f"median length {medians[0]:.0f} vs {medians[1]:.0f} characters")
    if medians[1] and abs(medians[0] - medians[1]) / medians[1] > LENGTH_DRIFT:
        quarters = [
            f"{float(length.quantile(0.25)):.0f} to {float(length.quantile(0.75)):.0f}"
            for length in lengths
        ]
        side = "longer" if medians[0] > medians[1] else "shorter"
        drift = abs(medians[0] - medians[1]) / medians[1] * 100
        warnings.append(
            f"sample rows run {drift:.0f}% {side} than the training rows: median "
            f"{medians[0]:.0f} vs {medians[1]:.0f} characters, middle half "
            f"{quarters[0]} vs {quarters[1]}"
        )
    missing = [
        float(frame.reindex(columns=features).isna().any(axis=1).mean()) * 100
        for frame in (sample, train)
    ]
    parts.append(f"missing values {_figure(missing[0])}% vs {_figure(missing[1])}%")
    if abs(missing[0] - missing[1]) > MISSING_POINTS:
        warnings.append(
            f"{_figure(missing[0])}% of sample rows have a missing value, "
            f"against {_figure(missing[1])}% of the training rows"
        )
    return SampleCheck("; ".join(parts), tuple(warnings))


def _quantile(ordered: Sequence[float], q: float) -> float:
    at = q * (len(ordered) - 1)
    low = math.floor(at)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (at - low)


def close_call(
    leader: Sequence[str],
    variant: Sequence[str],
    truth: Sequence[object],
    score: Callable[[list[Any], list[Any]], float],
    *,
    skip: Collection[str] = (),
    seed: int = DEFAULT_SEED,
    draws: int = BOOTSTRAP_DRAWS,
    band: float = BAND,
) -> tuple[Verdict, float, float, float]:
    """Is the variant clearly worse, clearly better, too close to call, or the same?

    Returns (verdict, gap, low, high): the variant's score less the leader's on every
    kept record, and the central `band` of that gap over paired bootstrap resamples.
    `score(truth, answers)` must be higher-is-better. A record where either answer is
    in `skip` is left out.
    """
    if not len(leader) == len(variant) == len(truth):
        raise ValueError(
            f"close_call needs one answer per record from each prompt: {len(leader)} "
            f"from the leader, {len(variant)} from the variant, {len(truth)} records"
        )
    kept = [i for i in range(len(truth)) if leader[i] not in skip and variant[i] not in skip]
    lead = [leader[i] for i in kept]
    var = [variant[i] for i in kept]
    true = [truth[i] for i in kept]
    if lead == var:
        return "same", 0.0, 0.0, 0.0
    point = score(true, var) - score(true, lead)
    rng = random.Random(seed)
    population = range(len(kept))
    gaps: list[float] = []
    for _ in range(draws):
        picks = rng.choices(population, k=len(kept))
        drawn_lead = [lead[i] for i in picks]
        drawn_var = [var[i] for i in picks]
        if drawn_lead == drawn_var:
            gaps.append(0.0)
            continue
        drawn_true = [true[i] for i in picks]
        gap = score(drawn_true, drawn_var) - score(drawn_true, drawn_lead)
        if not math.isnan(gap):
            gaps.append(gap)
    if not gaps:
        return "close", point, math.nan, math.nan
    gaps.sort()
    low = _quantile(gaps, (1 - band) / 2)
    high = _quantile(gaps, (1 + band) / 2)
    if high < 0:
        return "worse", point, low, high
    if low > 0:
        return "better", point, low, high
    return "close", point, low, high


__all__ = [
    "BAND",
    "BASE_FRACTION",
    "BOOTSTRAP_DRAWS",
    "DEFAULT_SEED",
    "MIN_PER_LABEL",
    "SAMPLE_RECORDS",
    "STEP",
    "SampleCheck",
    "Verdict",
    "base_floor",
    "base_size",
    "check_sample",
    "check_size",
    "close_call",
    "short_labels",
    "slice_order",
]
