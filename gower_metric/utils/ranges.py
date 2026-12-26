# Copyright (c) 2025 - 2026 the gower-metric developers
# SPDX-License-Identifier: MIT

import warnings

import numpy as np
import pandas as pd

from gower_metric._typing import AnyArray, DataFrameOrArray, FloatArray, FloatDType
from gower_metric.core.config import OutOfRangeStrategy


def as_floats(values: AnyArray, dtype: FloatDType = np.float64) -> FloatArray:
    """Return ``values`` as ``dtype``, reading a missing value as NaN.

    Args:
        values (AnyArray): array of numbers and missing values.
        dtype (FloatDType): float type of the result.

    Returns:
        FloatArray: ``values`` as ``dtype``.

    """
    try:  # objects and dates as float64 first: float16 cannot hold the -2**63 of a NaT
        floats = values.astype(np.float64 if values.dtype.kind in "OMm" else dtype)
    except TypeError:  # the cast refuses pd.NA
        return np.where(pd.isna(values), np.nan, values).astype(dtype)
    kind = values.dtype.kind
    if kind in "Mm" or (kind == "O" and (floats < -9e18).any()):  # noqa: PLR2004
        floats[pd.isna(values)] = np.nan
    return floats.astype(dtype, copy=False)


def scale_span(valid: FloatArray, method: str) -> float:
    """Compute the scaling span for a 1D array of valid (non-NaN) values.

    Args:
        valid (FloatArray): 1D array of floats (no NaNs).
        method (str): 'range' or 'iqr'.

    Returns:
        float:
            - span: max-min for 'range', Q3-Q1 for 'iqr', or 0.0 if constant/empty.

    Raises:
        ValueError: if method is unknown.

    """
    if valid.size == 0:
        return 0.0

    if method == "range":
        span = valid.max() - valid.min()
    elif method == "iqr":
        q75, q25 = np.percentile(valid, [75, 25])
        span = q75 - q25
    else:
        msg = f"Unknown method '{method}' for scaling."
        raise ValueError(msg)

    return float(span) if span > 0 else 0.0


def get_numeric_ranges(
    X: FloatArray,
    indices: list[int],
    method: str = "range",
) -> FloatArray:
    """Compute the range for each numeric column in X based on selected scale method.

    Applied only to ratio-scale and interval-scale data types.

    Args:
        X (FloatArray): array of shape (n_samples, n_features).
        indices (list[int]): list of column indices to treat as numeric.
        method (str): method for scaling, either 'range' or 'iqr'.

    Returns:
        FloatArray:
            - 1D array of length len(indices), where each entry is max(X[:, idx]) - min(X[:, idx]). For now we ignore NaNs. If all values are NaN or constant, range is set to 0.0.

    """
    ranges = np.empty(len(indices), dtype=float)
    for pos, j in enumerate(indices):
        col = as_floats(X[:, j])
        valid = col[~np.isnan(col)]
        ranges[pos] = scale_span(valid, method)
    return ranges


def get_numeric_bounds(
    X: FloatArray,
    indices: list[int],
) -> tuple[FloatArray, FloatArray]:
    """Compute per-column min and max for numeric columns, ignoring NaNs.

    Args:
        X (FloatArray): array of shape (n_samples, n_features).
        indices (list[int]): list of column indices.

    Returns:
        tuple[FloatArray, FloatArray]: (mins, maxs), each 1D of length len(indices).

    """
    mins = np.empty(len(indices), dtype=float)
    maxs = np.empty(len(indices), dtype=float)
    for pos, j in enumerate(indices):
        col = as_floats(X[:, j])
        valid = col[~np.isnan(col)]
        if valid.size == 0:
            mins[pos] = np.nan
            maxs[pos] = np.nan
        else:
            mins[pos] = valid.min()
            maxs[pos] = valid.max()
    return mins, maxs


def _extract_float_columns(
    X: DataFrameOrArray,
    indices: list[int],
) -> FloatArray:
    """Return the selected columns as a (n_samples, len(indices)) float64 array."""
    if isinstance(X, pd.DataFrame):
        part = X.iloc[:, indices]
        if not any(t.kind in "OMm" for t in part.dtypes):
            return np.asarray(part.to_numpy(dtype=np.float64))
        floats = np.empty(part.shape, order="F")
        for i, (_, col) in enumerate(part.items()):
            floats[:, i] = as_floats(col.to_numpy())
        return floats
    arr = np.asarray(X)
    return as_floats(arr[:, indices])


def bounds_in_precision(
    mins: FloatArray,
    maxs: FloatArray,
    data_type: FloatDType,
) -> tuple[FloatArray, FloatArray]:
    """Widen fitted bounds to what they round to in the model's precision.

    Args:
        mins (FloatArray): fitted minimums in float64.
        maxs (FloatArray): fitted maximums in float64.
        data_type (FloatDType): the precision the model computes in.

    Returns:
        tuple[FloatArray, FloatArray]: lower and upper bounds to compare with.

    """
    with np.errstate(over="ignore"):
        rounded_mins = mins.astype(data_type).astype(np.float64)
        rounded_maxs = maxs.astype(data_type).astype(np.float64)
    return np.minimum(mins, rounded_mins), np.maximum(maxs, rounded_maxs)


def window_in_precision(h: float, x: FloatArray, data_type: FloatDType) -> float:
    """Widen a window to the widest gap that the model's precision rounds to it.

    Args:
        h (float): fitted window in float64.
        x (FloatArray): the values it was fitted on, without NaN.
        data_type (FloatDType): the precision the model computes in.

    Returns:
        float: the window to compare exact gaps with. It stays ``h`` where the type
            holds the values, whole numbers or eighths, exactly.

    """
    with np.errstate(over="ignore", invalid="ignore"):
        eighths = x * 8
        exact = (eighths == np.trunc(eighths)) & (x == x.astype(data_type))
        window = data_type(h)
        if window in (0, np.inf) or exact.all():
            return h
        below_max = np.nextafter(np.finfo(data_type).max, data_type(0))
        half = float(np.spacing(min(window, below_max))) / 2
        widest = float(window) + half
        if data_type(widest) != window:  # halfway goes to the next number
            widest = float(np.nextafter(widest, 0))
    return widest


def check_out_of_range(
    X: DataFrameOrArray,
    indices: list[int],
    mins: FloatArray,
    maxs: FloatArray,
    feature_label: str,
    data_type: FloatDType,
) -> list[str]:
    """Check which columns have values outside the fitted [min, max].

    Args:
        X (DataFrameOrArray): input of shape (n_samples, n_features).
        indices (list[int]): column indices to check.
        mins (FloatArray): fitted minimums, length len(indices).
        maxs (FloatArray): fitted maximums, length len(indices).
        feature_label (str): label like "numeric" or "ratio_scale".
        data_type (FloatDType): the model's precision.

    Returns:
        list[str]: detail strings for offending columns (empty if all in range).

    """
    varies = np.asarray(maxs) > np.asarray(mins)
    kept = [j for j, v in zip(indices, varies, strict=True) if v]
    sub = _extract_float_columns(X, kept)
    if sub.shape[0] == 0:
        return []

    col_mins = np.fmin.reduce(sub, axis=0)
    col_maxs = np.fmax.reduce(sub, axis=0)

    fit_mins, fit_maxs = np.asarray(mins)[varies], np.asarray(maxs)[varies]
    lower, upper = bounds_in_precision(fit_mins, fit_maxs, data_type)
    violated = (col_mins < lower) | (col_maxs > upper)
    return [
        f"{feature_label} column {j}: "
        f"values in [{col_mins[pos]}, {col_maxs[pos]}], "
        f"fitted range [{fit_mins[pos]}, {fit_maxs[pos]}]"
        for pos, j in enumerate(kept)
        if violated[pos]
    ]


def enforce_oor_policy(
    X: DataFrameOrArray,
    *,
    strategy: OutOfRangeStrategy,
    numeric_indices: list[int],
    numeric_mins: FloatArray,
    numeric_maxs: FloatArray,
    ratio_scale_indices: list[int],
    ratio_mins: FloatArray,
    ratio_maxs: FloatArray,
    data_type: FloatDType,
    stacklevel: int = 3,
) -> None:
    """Enforce the out-of-range policy for numeric and ratio-scale columns.

    Checks for values outside the fitted [min, max] and collects the violations
    into a single warning or error. Does nothing when strategy is 'clip'.

    Args:
        X (DataFrameOrArray): input of shape (n_samples, n_features).
        strategy (OutOfRangeStrategy): 'clip', 'warning', or 'error'.
        numeric_indices (list[int]): fitted numeric column indices.
        numeric_mins (FloatArray): fitted minimums for numeric columns.
        numeric_maxs (FloatArray): fitted maximums for numeric columns.
        ratio_scale_indices (list[int]): fitted ratio-scale column indices.
        ratio_mins (FloatArray): fitted minimums for ratio-scale columns.
        ratio_maxs (FloatArray): fitted maximums for ratio-scale columns.
        data_type (FloatDType): the model's precision, in which the bounds are compared.
        stacklevel (int): stack depth for warnings.warn.

    Raises:
        ValueError: when strategy is 'error' and out-of-range values are found.

    """
    if strategy == "clip":
        return

    oor_details: list[str] = []
    if numeric_indices and numeric_mins.size > 0:
        oor_details.extend(
            check_out_of_range(
                X,
                numeric_indices,
                numeric_mins,
                numeric_maxs,
                "numeric",
                data_type,
            ),
        )
    if ratio_scale_indices and ratio_mins.size > 0:
        oor_details.extend(
            check_out_of_range(
                X,
                ratio_scale_indices,
                ratio_mins,
                ratio_maxs,
                "ratio_scale",
                data_type,
            ),
        )
    if not oor_details:
        return

    msg = (
        "Out-of-range values detected in transform data "
        "(distances will be clipped to [0, 1]):\n" + "\n".join(oor_details)
    )
    if strategy == "error":
        raise ValueError(msg)
    warnings.warn(msg, UserWarning, stacklevel=stacklevel)
