# Copyright (c) 2027 the gower-metric developers
# SPDX-License-Identifier: MIT

import math
from typing import TYPE_CHECKING, Final, cast

import numpy as np

from gower_metric._typing import FloatArray, FloatDType
from gower_metric.utils.ranges import scale_span, window_in_precision

if TYPE_CHECKING:
    from typing import Protocol

    class _Ldexp(Protocol):
        """NumPy 2.6 stubs omit the explicit output dtype for ldexp on arrays."""

        def __call__(
            self,
            x: FloatArray,
            exp: int,
            /,
            *,
            dtype: type[float],
        ) -> FloatArray: ...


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
    data = cast("_Ldexp", np.ldexp)(x, -1, dtype=float) if shift else x
    iqr = scale_span(data, "iqr")
    if iqr < 2 * info.tiny:
        # Keep fractional steps in the quartiles, clipping only distant outliers.
        shift = -info.maxexp
        data = cast("_Ldexp", np.ldexp)(x.clip(-0.25, 0.25), -shift, dtype=float)
        iqr = scale_span(data, "iqr")
        if not iqr:
            return 0.0
    data = np.subtract(data, data.min(), dtype=float)
    unit = np.frexp(data.max())[1]
    decay = n ** (-1 / 5)
    s = cast("np.float64", np.ldexp(np.ldexp(data, -unit).std(ddof=1, axis=0), unit))
    # Keep the powers of two out of the product until all factors are in.
    scale, power = np.frexp(min(s, iqr / 1.34))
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
    # Keep ties within rounding of the width and IQR, independent of the offset.
    room = 4 * math.ulp(max(h, np.ldexp(iqr, shift)))
    h += min(1e-12 * h, room, max(1 / 1024, 2 * math.ulp(h)))
    h = float(min(h, info.max))

    return h if dtype is None else window_in_precision(h, x, dtype)
