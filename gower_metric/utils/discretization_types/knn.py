# Copyright (c) 2025 - 2026 the gower-metric developers
# SPDX-License-Identifier: MIT

from typing import Final

import numpy as np

from gower_metric._typing import FloatArray, FloatDType

NAME: Final = "knn"


def bandwidth(
    x: FloatArray,
    k: int | None = None,
    dtype: FloatDType | None = None,
) -> float:
    """Compute the k-nearest neighbor bandwidth for a 1D array.

    Args:
        x (FloatArray): 1D array of data points
        k (Optional[int]): number of nearest neighbors to consider. If k is None or less than 1, it will be set to the square root of the number of points.
        dtype (FloatDType | None): float type the data are compared in. If given, the
            bandwidth is widened by the rounding of the data.

    Returns:
        float:
            - bandwidth value

    """
    x = np.sort(np.asarray(x, dtype=float))
    x = x[~np.isnan(x)]
    n = x.size

    if n <= 1:
        return 0.0

    k = int(np.sqrt(n)) if (k is None or k < 1) else k
    k = min(k, n - 1)
    h = float(np.median(x[k:] - x[:-k]))
    if dtype is None or h == 0:
        return h

    # Other gaps often equal h. Widen it by the rounding of values this near each
    # other, so that they stay inside (whole numbers and eighths are exact).
    with np.errstate(over="ignore", invalid="ignore"):
        x = np.unique(x)
        near = np.diff(x) <= 2 * h
        rounding = np.abs(x - x.astype(dtype))
        if (x % 0.125 != 0).any():
            single = (x == x.astype(np.float32)).all()
            eps = np.finfo(np.float32 if single else np.float64).eps
            rounding += eps * np.abs(x)
        paired = np.append(near, False) | np.append(False, near)
        paired &= rounding <= h / 4
    return h + min(2 * float(rounding.max(initial=0, where=paired)), h / 4)
