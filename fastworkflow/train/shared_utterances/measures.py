"""Word-count buckets and number summaries for the recorded statistics (bd fix-0iuo.19; cut to what runs in
fix-0iuo.23 round 4).

The quality measures of a generated set and the promotion gate were separate entry points that ``generate`` never ran;
they were deleted in round 4. What is left is what ``harvest.recorded_statistics`` (run by ``generate`` when a store is
given) uses: the caller's word-count buckets (``word_buckets``, ``bucket_label``), the reference size a noise bound
implies (``min_reference_for``) and a number summary (``distribution``). No model call; nothing here was fitted on a
data set.
"""
from __future__ import annotations

import math
import statistics
from typing import Sequence


def word_buckets(upper_bounds: Sequence[int]) -> tuple:
    """Word-count buckets ``((label, lowest, highest), ...)`` from the caller's increasing upper bounds; the last
    bucket is open."""
    out, low = [], 1
    for high in upper_bounds:
        out.append((str(low) if low == high else f"{low}-{high}", low, high))
        low = high + 1
    out.append((f"{low}+", low, math.inf))
    return tuple(out)


def min_reference_for(buckets: Sequence, max_noise: float) -> int:
    """The fewest reference values whose own sampling noise is at most *max_noise* (the caller's bound) in total
    variation: the expected TVD between a sample of n and its distribution over B buckets is at most
    ``0.5 * sqrt(B / n)``, so ``n >= B / (4 * max_noise**2)``."""
    return math.ceil(len(buckets) / (4 * max_noise ** 2))


def _r(x: float | None, nd: int = 4) -> float | None:
    return None if x is None else round(float(x), nd)


def percentile(values: Sequence[float], q: float) -> float | None:
    """Nearest-rank percentile (q in [0, 1]) of *values*; None when empty."""
    if not values:
        return None
    s = sorted(values)
    return s[max(0, min(len(s) - 1, math.ceil(q * len(s)) - 1))]


def distribution(values: Sequence[float]) -> dict:
    """``{n, mean, median, p10, p90, max}`` of numbers; the statistics are None when *values* is empty."""
    v = list(values)
    if not v:
        return {"n": 0, "mean": None, "median": None, "p10": None, "p90": None, "max": None}
    return {"n": len(v), "mean": _r(statistics.fmean(v), 3), "median": _r(statistics.median(v), 3),
            "p10": percentile(v, 0.1), "p90": percentile(v, 0.9), "max": max(v)}


def bucket_label(count: int, buckets: Sequence) -> str:
    """The label of the bucket *count* falls in (counts under 1 go to the first)."""
    c = max(count, 1)
    for label, lo, hi in buckets:
        if lo <= c <= hi:
            return label
    return buckets[-1][0]
