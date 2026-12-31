# Copyright (c) 2025 - 2026 the gower-metric developers
# SPDX-License-Identifier: MIT

from typing import Final

import numpy as np

from gower_metric._typing import FloatArray, FloatDType
from gower_metric.utils.ranges import EIGHTH, gaps_in_eighths, window_in_precision

NAME: Final = "knn"


@np.errstate(under="ignore")
def bandwidth(
    x: FloatArray,
    k: int | None = None,
    dtype: FloatDType | None = None,
) -> float:
    """Compute one window as the median gap between values k places apart.

    Args:
        x (FloatArray): 1D array of data points, in the float type of the table
        k (int | None): use the integer part of the square root of the number of
            observed values if None or below one. Cap k at one less than the count.
        dtype (FloatDType | None): float type the data are compared in. If given, the
            bandwidth is widened by the rounding of the data and of later rows.

    Returns:
        float:
            - bandwidth value

    """
    given = np.asarray(x).dtype
    if given not in (np.float16, np.float32):
        given = np.dtype(np.float64)
    x = np.sort(np.asarray(x, dtype=float))
    x = x[~np.isnan(x)]
    n = x.size

    if n <= 1:
        return 0.0

    k = int(np.sqrt(n)) if (k is None or k < 1) else k
    k = min(k, n - 1)
    with np.errstate(over="ignore"):
        gaps = x[k:] - x[:-k]
        h = float(np.median(gaps, overwrite_input=True))
        if np.isinf(h):  # either a gap or the sum of the two middle gaps overflowed
            h = 2 * float(np.median(x[k:] / 2 - x[:-k] / 2))
        elif dtype is not None and 0 < h <= np.finfo(float).tiny:
            # A half step must not admit the next representable gap.
            step = float(np.finfo(float).smallest_subnormal)
            return float(np.floor(np.median(gaps / step))) * step
    del gaps
    if dtype is None or h == 0:
        return h

    # Other gaps often equal h. Widen it by the rounding of values this near each
    # other, so that they stay inside. Compare gaps on the same grid after a shift.
    with np.errstate(over="ignore", invalid="ignore"):
        x = np.unique(x)
        near = np.diff(x) <= 2 * h
        own = np.spacing(np.abs(x).astype(given)).astype(float)
        half = np.spacing(np.abs(x).astype(dtype)).astype(float) / 2
        if (
            not gaps_in_eighths(x)
            or ((own > EIGHTH) & (x % np.minimum(2 * own, 1) != 0)).any()
        ):
            single = given == np.float64 and (x == x.astype(np.float32)).all()
            own = np.finfo(np.float32 if single else given).eps * np.abs(x)
            if given == np.float32 or single:
                # Bound the error of each gap by one step, including later
                # values up to h away where float32 may have a larger step.
                edge = np.minimum(np.abs(x) + h, max(-x[0], x[-1]))
                own = np.fmin(own, np.spacing(edge.astype(np.float32)))
                del edge
        else:
            own[(np.maximum(own, half) > 1 / 64) & (own <= 1)] = 0
            half[(half > 1 / 64) & (half < 1)] = 0
        rounding = np.maximum(np.abs(x - x.astype(dtype)), np.maximum(own, half))
        paired = np.append(near, False) | np.append(False, near)
        paired &= rounding <= h / 4
        widened = h + min(2 * float(rounding.max(initial=0, where=paired)), h / 4)
        window = window_in_precision(min(widened, float(np.finfo(dtype).max)), x, dtype)
        # Widening must not turn the entire fitted range into a tie.
        span = x[-1] - x[0]
        if h < span <= window and dtype(x[0]) == x[0] and dtype(x[-1]) == x[-1]:
            return float(np.nextafter(span, 0))
    return window
