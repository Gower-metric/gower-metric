# Copyright (c) 2025 - 2026 the gower-metric developers
# SPDX-License-Identifier: MIT

from typing import Final

import numpy as np

from gower_metric._typing import FloatArray, FloatDType
from gower_metric.utils.ranges import window_in_precision

NAME: Final = "knn"


@np.errstate(under="ignore")
def bandwidth(
    x: FloatArray,
    k: int | None = None,
    dtype: FloatDType | None = None,
) -> float:
    """Compute the k-nearest neighbor bandwidth for a 1D array.

    Args:
        x (FloatArray): 1D array of data points, in the float type of the table
        k (Optional[int]): number of nearest neighbors to consider. If k is None or less than 1, it will be set to the square root of the number of points.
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
    h = 2 * float(np.median((x[k:] - x[:-k]) / 2))  # huge gaps would overflow
    if dtype is None or h == 0:
        return h

    # Other gaps often equal h. Widen it by the rounding of values this near each
    # other, so that they stay inside (whole numbers and eighths that fit are exact).
    with np.errstate(over="ignore", invalid="ignore"):
        x = np.unique(x)
        near = np.diff(x) <= 2 * h
        own = np.spacing(np.abs(x).astype(given)).astype(float)
        half = np.spacing(np.abs(x).astype(dtype)).astype(float) / 2
        if (x % np.clip(2 * own, 0.125, 1) != 0).any():
            single = given == np.float64 and (x == x.astype(np.float32)).all()
            own = np.finfo(np.float32 if single else given).eps * np.abs(x)
        else:
            own[(np.maximum(own, half) > 1 / 64) & (own <= 1)] = 0
            half[(half > 1 / 64) & (half < 1)] = 0
        rounding = np.maximum(np.abs(x - x.astype(dtype)), np.maximum(own, half))
        paired = np.append(near, False) | np.append(False, near)
        paired &= rounding <= h / 4
    h += min(2 * float(rounding.max(initial=0, where=paired)), h / 4)
    return window_in_precision(min(h, float(np.finfo(dtype).max)), x, dtype)
