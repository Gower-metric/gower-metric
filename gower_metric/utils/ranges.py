# Copyright (c) 2027 the gower-metric developers
# SPDX-License-Identifier: MIT

import warnings
from collections.abc import Sequence
from contextlib import suppress
from datetime import date, datetime, timedelta
from decimal import Context, Decimal
from fractions import Fraction
from typing import Any, TypeGuard

import numpy as np
import pandas as pd
from pandas.api.types import infer_dtype

from gower_metric._typing import AnyArray, DataFrameOrArray, FloatArray, FloatDType
from gower_metric.core.config import OutOfRangeStrategy
from gower_metric.core.exceptions import PrecisionLossError, _warn_user
from gower_metric.utils.to_array import PER_NS, as_array, column_values

EIGHTH = 1 / 8
_FLOAT32_OVERFLOW = 2**128 - 2**103  # Halfway from the largest float32 to 2**128.
_COMPLEX = "A numeric column holds complex numbers."

_DATELESS = {
    "boolean",
    "decimal",
    "floating",
    "integer",
    "integer-na",
    "mixed-integer-float",
    "string",
}
"""What pandas calls objects that are numbers or text without any date."""


def _time_scale(dtype: np.dtype[Any]) -> tuple[int, int | None]:
    """Return nanoseconds per tick as a ratio, or calendar months and None."""
    name, step = np.datetime_data(dtype)
    if dtype.kind == "M" and name in ("Y", "M"):
        return step * (12 if name == "Y" else 1), None
    if name == "ns" or name in PER_NS:
        return step, PER_NS.get(name, 1)
    # Apply the multiple after converting a single month or year.
    return step * int(np.ones((), f"m8[{name}]").astype("m8[ns]").astype(np.int64)), 1


def _calendar_ns(ticks: int) -> int:
    """Convert only the months left in a 400-year cycle to int64 days."""
    cycles, months = divmod(ticks, 4800)
    days = np.datetime64(months, "M").astype("M8[D]").astype(np.int64)
    return (cycles * 146097 + int(days)) * 86400 * 10**9


def _in_nanoseconds(values: Any, dtype: FloatDType) -> FloatArray:
    """Return dates since 1970 and durations in nanoseconds, NaT as NaN."""
    missing = np.isnat(values)
    single = issubclass(dtype, np.float32)
    target = dtype if single else np.float64
    if values.dtype.str.endswith("[ns]"):
        return np.where(missing, np.nan, values.astype(target))
    count = np.where(missing, 0, values.astype(np.int64))
    step, per_ns = _time_scale(values.dtype)
    if per_ns == 1:
        limit = np.iinfo(np.int64).max // step
        if limit and ((count >= -limit) & (count <= limit)).all():
            return np.where(missing, np.nan, (count * step).astype(target))
    # Multiply as integers before rounding, even outside the int64 range.
    numbers = np.empty(count.shape)
    divisor = per_ns or 1
    for i, n in enumerate(count.flat):
        ticks = int(n) * step
        if per_ns is None:
            ticks = _calendar_ns(ticks)
        whole, part = divmod(ticks, divisor)
        if single and not part and -(2**63) <= whole < 2**63:
            numbers.flat[i] = np.float32(np.int64(whole))
        else:
            numbers.flat[i] = ticks / divisor
    return np.where(missing, np.nan, numbers)


def _unrounded(value: Any) -> object:
    """Compare times in nanoseconds without rounding or overflowing int64."""
    if isinstance(value, date):
        value = pd.Timestamp(value).to_numpy()
    elif isinstance(value, timedelta):
        value = pd.Timedelta(value).to_numpy()
    if isinstance(value, (np.datetime64, np.timedelta64)):
        step, per_ns = _time_scale(value.dtype)
        ticks = int(value.astype(np.int64)) * step
        if per_ns is None:
            return _calendar_ns(ticks)
        return ticks if per_ns == 1 else Fraction(ticks, per_ns)
    if isinstance(value, (np.integer, np.bool_)):
        return int(value)
    return value


def varies_before_rounding(column: AnyArray) -> bool:
    """Check a collapsed time or decimal column in its original precision."""
    if column.dtype.kind in "mM":
        return bool(np.fmin.reduce(column) != np.fmax.reduce(column))
    if column.dtype.kind != "O":
        return False
    kinds = (Decimal, date, timedelta, np.datetime64, np.timedelta64)
    first = next(
        (v for v in column if isinstance(v, kinds) and not bool(pd.isna(v))),
        None,
    )
    if first is None:
        return False
    reference = _unrounded(first)
    scalars = (*kinds, int, float, Fraction, np.number, np.bool_, str, bytes)
    for cell in column:
        if not isinstance(cell, scalars):
            continue
        value = bytes.decode(cell) if isinstance(cell, bytes) else cell
        if isinstance(value, str):
            # Text already accepted by float may exceed Decimal's exponent range.
            parsed = Decimal(value, context=Context(traps=[]))
            value = float(value) if parsed.is_nan() else parsed
        if bool(pd.isna(value)):
            continue
        if isinstance(value, (float, np.floating)):
            value = np.asarray(value).flat[0]  # Strip enum names.
            # Accept both the short decimal spelling and the exact binary value.
            if not value.is_integer() and reference == Decimal(str(value)):
                continue
            value = Fraction(*value.as_integer_ratio())
        if _unrounded(value) != reference:
            return True
    return False


def _without_dates(column: AnyArray, dtype: FloatDType) -> AnyArray:
    """Return a column of objects with its dates or durations in nanoseconds."""
    missing = pd.isna(column) | [v is np.ma.masked for v in column]
    cells = column[~missing]
    kinds = {*map(type, cells)}
    if any(issubclass(t, (complex, np.complexfloating)) for t in kinds):
        raise TypeError(_COMPLEX)
    numbers = np.full(column.shape, np.nan)
    if np.datetime64 in kinds or np.timedelta64 in kinds:
        if len(kinds) == 1 and len(units := {v.dtype for v in cells}) == 1:
            numbers[~missing] = _in_nanoseconds(cells.astype(units.pop()), dtype)
            return numbers
    elif any(issubclass(t, (date, timedelta)) for t in kinds):
        if kinds == {date}:
            cells = cells.astype("datetime64[D]")
        with suppress(ValueError):
            known = pd.Series(cells).infer_objects()
            if known.dtype.kind in "mM":
                unit = f"{known.dtype.kind}8[{known.dt.unit}]"
                numbers[~missing] = _in_nanoseconds(known.to_numpy(unit), dtype)
                return numbers
    if int in kinds:  # NumPy turns a nanosecond into an integer
        cells[:] = [
            v.item()
            if isinstance(v, np.generic) and v.dtype.str.endswith("[ns]")
            else v
            for v in cells
        ]
    for box, *types in (
        (pd.Timestamp, date, np.datetime64),
        (pd.Timedelta, timedelta, np.timedelta64),
    ):
        dated = [isinstance(v, tuple(types)) for v in cells]
        if any(dated) and not all(dated):
            msg = "A numeric column mixes dates or durations with other values."
            raise TypeError(msg)
        if any(dated):  # each in its own unit
            numbers[~missing] = [
                _in_nanoseconds(
                    v if isinstance(v, types[-1]) else box(v).to_numpy(),
                    dtype,
                )
                for v in cells
            ]
            return numbers
    return np.where(missing, np.nan, column)


def _is_whole_decimal(value: object) -> TypeGuard[Decimal]:
    """Recognise whole decimals without setting the caller's rounding flags."""
    return (
        isinstance(value, Decimal)
        and value.is_finite()
        and value == value.to_integral_value()
    )


def as_floats(values: AnyArray, dtype: FloatDType = np.float64) -> FloatArray:
    """Return ``values`` as ``dtype``, reading a missing value as NaN.

    Args:
        values (AnyArray): array of numbers, dates or durations and missing values.
        dtype (FloatDType): float type of the result.

    Returns:
        FloatArray: ``values`` as ``dtype``, dates and durations in nanoseconds.

    Raises:
        TypeError: If ``values`` holds complex numbers, or dates beside numbers.

    """
    if (
        values.dtype.kind == "O"
        and values.size
        and infer_dtype(values, skipna=False) not in _DATELESS
    ):
        if values.ndim > 1:
            return np.column_stack([as_floats(column, dtype) for column in values.T])
        values = _without_dates(values, dtype)
    if values.dtype.kind in "mM":
        values = _in_nanoseconds(values, dtype)
    if values.dtype.kind == "c":
        raise TypeError(_COMPLEX)
    with np.errstate(under="ignore"):
        try:
            result = values.astype(dtype)
        except TypeError:  # the cast refuses pd.NA
            result = np.where(pd.isna(values), np.nan, values).astype(dtype)
    if values.dtype == object and issubclass(dtype, np.float32):
        # A Python int in an object array otherwise goes through float64 first.
        large = abs(result) >= 2**53
        if large.any():
            raw = values[large]
            if infer_dtype(raw, skipna=False) == "integer":
                try:
                    result[large] = raw.astype(np.int64)
                except OverflowError:
                    pass
                else:
                    return result
            for at in np.flatnonzero(large):
                value: object = values.flat[at]
                if _is_whole_decimal(value) and value.copy_abs() < _FLOAT32_OVERFLOW:
                    value = int(value)
                if isinstance(value, int):
                    # Round to odd in 53 bits so float64 cannot invent a float32 tie.
                    step = 1 << max(0, value.bit_length() - 53)
                    top, rest = divmod(value, step)
                    rounded = (top | 1) * step if rest else value
                    result.flat[at] = np.float32(rounded)
    return result


def numeric_values(
    values: AnyArray,
    columns: int | list[int],
    dtype: FloatDType,
    names: "Sequence[object] | pd.Index[Any] | None" = None,
) -> FloatArray:
    """Convert a column or block, identifying invalid text in the original table."""
    try:
        return as_floats(values, dtype)
    except ValueError as exc:
        if type(exc) is not ValueError:
            raise
        if isinstance(columns, int):
            j = columns
        elif len(columns) == 1:
            j = columns[0]
        else:
            # Do not retry custom conversions or blame unrelated text for their errors.
            text = (str, bytes, np.str_, np.bytes_)
            plain: tuple[type, ...] = (*text, int, float, bool, Decimal, Fraction)
            dates = (date, datetime, timedelta, pd.Timestamp, pd.Timedelta)
            missing = (type(None), type(pd.NA), type(pd.NaT), type(np.ma.masked))
            ordinary = (*plain, *dates, *missing, *np.sctypeDict.values())
            if values.dtype.kind == "O" and any(
                type(v) not in ordinary for v in values.flat
            ):
                raise
            for index, column in zip(columns, values.T, strict=True):
                try:
                    for v in column:
                        if type(v) in text:
                            float(v)
                except ValueError as bad:
                    if str(bad) == str(exc):
                        j = index
                        break
            else:
                raise
        name = names[j] if names is not None else j
        msg = f"Column {name!r}: {exc}"
        raise ValueError(msg) from exc


def scale_span(valid: np.typing.NDArray[Any], method: str) -> float:
    """Compute the scaling span for a 1D array of valid (non-NaN) values.

    Args:
        valid (ndarray): 1D array of floats or integers (no NaNs).
        method (str): 'range' or 'iqr'.

    Returns:
        float:
            - span: max-min for 'range', Q3-Q1 for 'iqr', or 0.0 if constant/empty.

    Raises:
        ValueError: if method is unknown.

    """
    if valid.size == 0:
        return 0.0

    boxed = valid.dtype == object and infer_dtype(valid) == "integer"
    if boxed:
        valid = np.fromiter(map(int, valid), dtype=object, count=valid.size)
    if method == "range":
        if valid.dtype.kind in "iu" or boxed:
            try:
                return float(int(valid.max()) - int(valid.min()))
            except OverflowError:
                return np.inf
        span = valid.max() - valid.min()
    elif method == "iqr":
        if valid.size > 1 and (
            boxed or (valid.dtype.kind in "fiu" and np.isfinite(valid).all())
        ):
            # The linear quartiles use mirrored positions. Interpolate the
            # two gaps exactly so a large offset cannot erase a quarter step.
            i, r = divmod(valid.size - 1, 4)
            indices = [i, i + 1, -i - 2, -i - 1]
            points = np.partition(valid, indices, axis=None)[indices]
            a, b, c, d = (Fraction(*x.as_integer_ratio()) for x in points.tolist())
            try:
                return float(((4 - r) * (d - a) + r * (c - b)) / 4)
            except OverflowError:
                return np.inf
        # Preserve NumPy's handling of non-finite inputs.
        with np.errstate(under="ignore"):
            q75, q25 = np.percentile(valid, [75, 25])
        span = q75 - q25
    else:
        msg = f"Unknown method '{method}' for scaling."
        raise ValueError(msg)

    return float(span) if span > 0 else 0.0


def get_numeric_ranges(
    X: AnyArray,
    indices: list[int],
    method: str = "range",
    data_type: FloatDType | None = None,
    col_names: Sequence[object] | None = None,
) -> FloatArray:
    """Compute the range for each numeric column in X based on selected scale method.

    Applied only to ratio-scale and interval-scale data types.

    Args:
        X (AnyArray): array of shape (n_samples, n_features).
        indices (list[int]): list of column indices to treat as numeric.
        method (str): method for scaling, either 'range' or 'iqr'.
        data_type (FloatDType): if given, check that integer variation survives.
        col_names (Sequence[object]): optional column names for errors.

    Returns:
        FloatArray:
            - One range or interquartile range per selected column, ignoring
              NaNs. A constant or entirely missing column has a span of zero.

    """
    ranges = np.empty(len(indices), dtype=float)
    exact = 1 << (np.finfo(data_type or np.float64).nmant + 1)
    for pos, j in enumerate(indices):
        col = numeric_values(X[:, j], j, np.float64, col_names)
        present = ~np.isnan(col)
        valid: AnyArray = col[present]
        large = valid.size and (valid.min() <= -exact or valid.max() >= exact)
        raw = X[present, j] if large else valid
        kind = infer_dtype(raw, skipna=False) if large else None
        if kind == "integer":
            try:
                valid = raw.astype(np.uint64 if valid.min() >= 0 else np.int64)
            except OverflowError:  # Python integers can exceed both widths.
                valid = raw
            lo, hi = valid.min(), valid.max()
            if data_type is not None and lo != hi:
                with np.errstate(over="ignore"):
                    a, b = as_floats(np.array([lo, hi], dtype=valid.dtype), data_type)
                # Leave overflow to check_precision unless float64 hid the variation.
                if not (np.isfinite(a) and np.isfinite(b)):
                    a, b = float(lo), float(hi)
                if a == b:
                    name = col_names[j] if col_names is not None else j
                    msg = (
                        f"Column {name!r}: {np.dtype(data_type).name} cannot store "
                        "its integers as distinct finite values. Subtract a common "
                        "offset before conversion."
                    )
                    raise PrecisionLossError(msg)
        elif kind in {"decimal", "mixed-integer"} and np.dtype(data_type).type in (
            np.float32,
            np.float64,
        ):
            # Boolean indexing already made a copy. Keep fractional columns intact.
            for i, value in enumerate(raw):
                if _is_whole_decimal(value) and np.isfinite(float(value)):
                    raw[i] = int(value)
            if infer_dtype(raw, skipna=False) == "integer":
                valid = raw
        # Let check_precision report an overflowing span with the column name.
        with np.errstate(over="ignore" if method == "range" else None):
            ranges[pos] = scale_span(valid, method)
    return ranges


def get_numeric_bounds(
    X: FloatArray,
    indices: list[int],
    data_type: FloatDType = np.float64,
) -> tuple[FloatArray, FloatArray]:
    """Compute per-column min and max for numeric columns, ignoring NaNs.

    Args:
        X (FloatArray): array of shape (n_samples, n_features).
        indices (list[int]): list of column indices.
        data_type (FloatDType): the precision used to compare rows.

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
            if not issubclass(data_type, np.float32):
                continue
            # An integer can round to a float32 midpoint in float64.
            for bounds, extreme in ((mins, np.min), (maxs, np.max)):
                edge = bounds[pos]
                if 2**53 <= abs(edge) <= np.finfo(np.float32).max:
                    low, high = np.nextafter(edge, [-np.inf, np.inf]).astype(np.float32)
                    if low != high:
                        actual = extreme(as_floats(X[col == edge, j], data_type))
                        if actual != np.float32(edge):
                            bounds[pos] = np.nextafter(edge, float(actual))
    return mins, maxs


def _extract_float_columns(
    X: DataFrameOrArray,
    indices: list[int],
    data_type: FloatDType,
    names: "pd.Index[Any] | None" = None,
) -> FloatArray:
    """Return the selected columns in the model's precision."""
    if isinstance(X, pd.DataFrame):
        part = X.iloc[:, indices]
        if not any(t.kind in "OMmc" for t in part.dtypes):
            return np.asarray(part.to_numpy(dtype=data_type))
        floats = np.empty(part.shape, dtype=data_type, order="F")
        for i, (_, col) in enumerate(part.items()):
            values = column_values(col, keep_integers=issubclass(data_type, np.float32))
            floats[:, i] = numeric_values(values, indices[i], data_type, X.columns)
        return floats
    return numeric_values(as_array(X)[:, indices], indices, data_type, names)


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
    with np.errstate(over="ignore", under="ignore"):
        rounded_mins = mins.astype(data_type).astype(np.float64)
        rounded_maxs = maxs.astype(data_type).astype(np.float64)
    return np.minimum(mins, rounded_mins), np.maximum(maxs, rounded_maxs)


def gaps_in_eighths(x: FloatArray) -> bool:
    """Check for multiples of one eighth between values, regardless of the origin."""
    # Keep the remainder near zero. Ordinary modulo can round tiny negatives to 1/8.
    remainder = np.fmod(x, EIGHTH)
    remainder[remainder >= EIGHTH / 2] -= EIGHTH
    remainder[remainder < -EIGHTH / 2] += EIGHTH
    return bool((remainder == remainder[:1]).all())


def window_in_precision(h: float, x: FloatArray, data_type: FloatDType) -> float:
    """Widen a window to the widest gap that the model's precision rounds to it.

    Args:
        h (float): fitted window in float64.
        x (FloatArray): the values it was fitted on, without NaN.
        data_type (FloatDType): the precision the model computes in.

    Returns:
        float: the window to compare exact gaps with. It stays ``h`` where the type
            holds all values exactly and their gaps are multiples of one eighth.

    """
    with np.errstate(over="ignore", invalid="ignore"):
        window = data_type(h)
        if window in (0, np.inf) or (
            gaps_in_eighths(x) and (x == x.astype(data_type)).all()
        ):
            return h
        below_max = np.nextafter(np.finfo(data_type).max, data_type(0))
        half = float(np.spacing(min(window, below_max))) / 2
        widest = float(window) + half
        if data_type(widest) != window:  # halfway goes to the next number
            widest = float(np.nextafter(widest, 0))
    return widest


def unstorable(kind: str, column: int) -> ValueError:
    """Report infinity in a numeric column as the kernel does."""
    msg = f"X: {kind} column {column} holds a value this precision cannot store."
    return ValueError(msg)


def check_out_of_range(
    X: DataFrameOrArray,
    indices: list[int],
    mins: FloatArray,
    maxs: FloatArray,
    feature_label: str,
    data_type: FloatDType,
    strategy: OutOfRangeStrategy = "error",
    names: "pd.Index[Any] | None" = None,
) -> list[str]:
    """Check which columns have values outside the fitted [min, max].

    Args:
        X (DataFrameOrArray): input of shape (n_samples, n_features).
        indices (list[int]): column indices to check.
        mins (FloatArray): fitted minimums, length len(indices).
        maxs (FloatArray): fitted maximums, length len(indices).
        feature_label (str): "numeric" or "ratio_scale_interval".
        data_type (FloatDType): the model's precision.
        strategy (OutOfRangeStrategy): how to report out-of-range values.
        names (pd.Index | None): fitted column names for conversion errors.

    Returns:
        list[str]: detail strings for offending columns (empty if all in range).

    """
    varies = np.asarray(maxs) > np.asarray(mins)
    kept = [j for j, v in zip(indices, varies, strict=True) if v]
    with np.errstate(over="ignore", under="ignore"):
        sub = _extract_float_columns(X, kept, data_type, names)
    if sub.shape[0] == 0:
        return []

    col_mins = np.fmin.reduce(sub, axis=0)
    col_maxs = np.fmax.reduce(sub, axis=0)

    if strategy == "warning":
        infinite = np.isinf(col_mins) | np.isinf(col_maxs)
        if infinite.any():
            raise unstorable(feature_label, kept[infinite.argmax()])

    fit_mins, fit_maxs = np.asarray(mins)[varies], np.asarray(maxs)[varies]
    lower, upper = bounds_in_precision(fit_mins, fit_maxs, data_type)
    violated = (col_mins < lower) | (col_maxs > upper)
    details = []
    for pos, j in enumerate(kept):
        if violated[pos]:
            with np.errstate(under="ignore"):
                low = sub.dtype.type(lower[pos])
                high = sub.dtype.type(upper[pos])
            details.append(
                f"X: {feature_label} column {j}: "
                f"values in [{col_mins[pos]:.17g}, {col_maxs[pos]:.17g}], "
                f"{sub.dtype.name} bounds [{low:.17g}, {high:.17g}]",
            )
    return details


def enforce_oor_policy(  # noqa: PLR0913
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
    stacklevel: int | None = None,
    names: "pd.Index[Any] | None" = None,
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
        stacklevel (int | None): override the default location of the caller.
        names (pd.Index | None): fitted column names for conversion errors.

    Raises:
        ValueError: for infinity with 'warning' or any out-of-range value with 'error'.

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
                strategy,
                names,
            ),
        )
    if ratio_scale_indices and ratio_mins.size > 0:
        oor_details.extend(
            check_out_of_range(
                X,
                ratio_scale_indices,
                ratio_mins,
                ratio_maxs,
                "ratio_scale_interval",
                data_type,
                strategy,
                names,
            ),
        )
    if not oor_details:
        return

    msg = "Out-of-range values detected"
    if strategy == "warning":
        msg += " (distances will be clipped to [0, 1])"
    msg += ":\n" + "\n".join(oor_details)
    if strategy == "error":
        raise ValueError(msg)
    if stacklevel is None:
        _warn_user(msg)
    else:
        warnings.warn(msg, UserWarning, stacklevel=stacklevel)
