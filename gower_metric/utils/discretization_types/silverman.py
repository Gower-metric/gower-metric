# Copyright (c) 2025 - 2026 the gower-metric developers
# SPDX-License-Identifier: MIT

from typing import Final

import numpy as np

from gower_metric._typing import FloatArray, FloatDType

MIN_SAMPLES: int = 2
NAME: Final = "silverman"


@np.errstate(under="ignore")
def bandwidth(
    x: FloatArray,
    c: float = 1.06,
    dtype: FloatDType | None = None,
) -> float:
    """Calculate Silverman's rule of thumb bandwidth for kernel density estimation.

    Args:
        x (FloatArray): Input data array.
        c (int | float): Silverman constant in the formula
            ``h = c * min(s, IQR / 1.34) * n ** (-1/5)``. Default ``1.06``.
        dtype (FloatDType | None): float type the data are compared in.

    Returns:
        float: Calculated bandwidth, ensuring it is non-negative.

    """
    x = x[~np.isnan(x)]
    n = x.size

    if n < MIN_SAMPLES:
        return 0.0

    unit = np.frexp(np.abs(x).max())[1]  # so that no square is too small or too large
    s = np.ldexp(np.ldexp(x, -unit).std(ddof=1, axis=0), unit)
    q75, q25 = np.percentile(x, [75, 25])
    iqr = q75 - q25
    h = c * min(s, iqr / 1.34) * n ** (-1 / 5)
    # Room for the rounding above, so that a gap equal to h stays inside.
    room = 4 * np.spacing(max(h, abs(q25), abs(q75)))
    h += min(1e-12 * h, room, max(1 / 1024, 4 * np.spacing(h)))
    with np.errstate(over="ignore", invalid="ignore"):
        window = np.asarray(h, dtype)
        steps = x / max(np.spacing(window), 0.125)
        exact = (steps == np.trunc(steps)) & (x == x.astype(dtype))
    if h < float(window) and exact.all():
        h = np.nextafter(window, 0)  # rounded up, it lets in a wider gap

    return float(max(h, 0.0))
