# Copyright (c) 2025 - 2026 the gower-metric developers
# SPDX-License-Identifier: MIT

import math
from typing import Final

import numpy as np

from gower_metric._typing import FloatArray, FloatDType
from gower_metric.utils.ranges import window_in_precision

MIN_SAMPLES: int = 2
NAME: Final = "silverman"


@np.errstate(under="ignore", over="ignore")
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
    info = np.finfo(float)
    shift = int(x.dtype.kind == "f" and unit == np.finfo(x.dtype).maxexp)
    data = np.ldexp(x, -1, dtype=float) if shift else x
    q75, q25 = np.percentile(data, [75, 25])
    edge = max(abs(q25), abs(q75))
    decay = n ** (-1 / 5)
    # Centre if rounding a quartile could exceed the allowance below.
    iqr = q75 - q25
    step = math.ulp(edge)
    multiplier = float(c) * decay / 1.34
    room = max(4 * math.ulp(float(iqr) * multiplier), min(1 / 1024, 4 * step))
    if iqr <= max(2 * info.tiny, 1e12 * step) or (
        iqr < edge and step * multiplier >= room
    ):
        if edge < info.tiny / info.eps:
            # Scale tiny gaps up, clipping only distant outliers.
            centred = x - np.ldexp(q25, shift)
            shift = -info.maxexp
            data = np.ldexp(centred.clip(-0.5, 0.5), -shift)
        else:
            data = data - q25
        q75, q25 = np.percentile(data, [75, 25])
        if q75 == q25:
            return 0.0
        unit = np.frexp(np.abs(data).max())[1]
    s = np.ldexp(np.ldexp(data, -unit).std(ddof=1, axis=0), unit)
    # Keep the powers of two out of the product until all factors are in.
    scale, power = np.frexp(min(s, (q75 - q25) / 1.34))
    factor, exponent = math.frexp(c)
    width = factor * scale * decay
    power += shift + exponent
    h = np.ldexp(width, power)
    # Direct callers may supply a narrower type than fit uses.
    if x.dtype in (np.float16, np.float32) and (
        h == np.inf or min(h, s) < np.finfo(x.dtype).tiny
    ):
        return bandwidth(x.astype(float), c, dtype)
    if h < info.tiny:
        # Apply the rounding allowance before we lose fractional steps.
        if dtype is not None and np.ldexp(h, -power) > width + 4 * math.ulp(width):
            h = np.nextafter(h, 0)
        return float(max(h, 0.0))
    if h == np.inf:
        return float(h)
    # Room for the rounding above, so that a gap equal to h stays inside.
    room = 4 * np.spacing(max(h, np.ldexp(max(abs(q25), abs(q75)), shift)))
    h += min(1e-12 * h, room, max(1 / 1024, 4 * np.spacing(h)))
    h = float(min(h, info.max))

    return h if dtype is None else window_in_precision(h, x, dtype)
