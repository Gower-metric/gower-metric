# Copyright (c) 2027 the gower-metric developers
# SPDX-License-Identifier: MIT

import os
import sys
import threading
from collections import UserString
from collections.abc import Callable, Iterable, Sequence
from contextlib import suppress
from datetime import MAXYEAR, MINYEAR, date, datetime, timedelta
from decimal import Decimal
from fractions import Fraction
from itertools import chain
from mmap import mmap
from typing import TYPE_CHECKING, Any, TypeGuard, cast

import numpy as np
import pandas as pd
from numpy.ma import MaskedArray

from gower_metric._typing import AnyArray, DataFrameOrArray, ObjectArray, Record
from gower_metric.core.config import DurationLabel, duration_label

if TYPE_CHECKING or sys.version_info >= (3, 14):
    _BufferView = memoryview[Any]
else:
    _BufferView = memoryview

TABLE_NDIM = 2
_MANY_FORMS = (date, np.datetime64, timedelta, np.timedelta64, Decimal, Fraction)
PER_NS = {"ps": 1000, "fs": 10**6, "as": 10**9}


def _isna(value: object) -> bool:
    """Check a scalar, including types missing from older pandas stubs."""
    isna = cast("Callable[[object], object]", pd.isna)
    return bool(isna(value))


def is_sequence(data: object) -> TypeGuard[Sequence[Any]]:
    """Identify sequences of rows or cells without unwrapping array buffers."""
    if isinstance(data, (list, tuple)):
        return True
    if isinstance(data, memoryview):
        _ = data.ndim  # Reject a released view without creating a child.
        return False
    if not isinstance(data, Sequence) or isinstance(
        data,
        (str, UserString, np.ndarray),
    ):
        return False
    try:
        memoryview(data)  # type: ignore[arg-type]  # Probe the buffer protocol on 3.11.
    except TypeError:
        return True
    return False


class _ArrayView:
    """Keep the original array visible for overlap checks on file mappings."""

    def __init__(self, base: AnyArray | mmap, array: AnyArray) -> None:
        self.base = base
        self.array = array
        self.__array_interface__ = array.__array_interface__
        self.__array_interface__["strides"] = array.strides


class _Reader:
    """Lock the shared view count only while creating or releasing a child."""

    lock = threading.RLock()

    def __init__(self, view: _BufferView) -> None:
        self.view = view

    def __buffer__(self, flags: int, /) -> _BufferView:
        with self.lock:
            return memoryview(self.view)

    def __release_buffer__(self, buffer: _BufferView, /) -> None:
        with self.lock:
            buffer.release()

    @classmethod
    def after_fork(cls) -> None:
        """Replace the lock inherited from the parent."""
        cls.lock = threading.RLock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_Reader.after_fork)


def buffer_array(view: _BufferView) -> AnyArray:
    """Keep the caller's view releasable while NumPy holds its own view."""
    if sys.version_info >= (3, 13) and not sys._is_gil_enabled():  # noqa: SLF001
        array = np.asarray(_Reader(view), copy=False)
        root: object
        owner = root = view.obj
        while type(root) is np.ndarray:
            root = root.base
        if root is not None and isinstance(owner, (np.ndarray, mmap)):
            # A buffer export hides the original mapping from out validation.
            mapped = np.asarray(_ArrayView(owner, array), copy=False)
            return mapped if mapped.dtype == array.dtype else mapped.view(array.dtype)
        return array
    return np.asarray(view, copy=False)


def loses_type(dtype: np.dtype[Any], *, fitting: bool = False) -> bool:
    """Tell whether casting to object can drop a time unit or widen a float."""
    if dtype.type in (np.float16, np.float32):
        return not fitting
    return dtype.kind == "m" or (
        dtype.kind == "M" and np.datetime_data(dtype)[0] != "generic"
    )


def _calendar_objects(values: AnyArray) -> ObjectArray | None:
    """Keep Python labels where possible and NumPy units outside that range."""
    unit, step = np.datetime_data(values.dtype.str)
    if unit in ("ns", "generic") or unit in PER_NS:
        return None
    if values.dtype.kind == "M":
        # Round down in the source unit, including weeks and calendar months.
        base = f"M8[{unit}]"
        before = np.datetime64("0000-12-31T23:59:59.999999")
        last = np.datetime64("9999-12-31T23:59:59.999999")
        low = int(before.astype(base).astype(np.int64)) // step + 1
        high = int(last.astype(base).astype(np.int64)) // step
    else:
        if unit in ("Y", "M"):
            return None
        # pandas reads a Python timedelta in whole microseconds.
        micros = int(np.ones((), f"m8[{unit}]") / np.timedelta64(1, "us"))
        high = np.iinfo(np.int64).max // (micros * step)
        low = -high
    values = cast("np.typing.NDArray[np.datetime64 | np.timedelta64]", values)
    ticks = values.view(f"{values.dtype.str[0]}i8")
    outside = ((ticks < low) | (ticks > high)) & ~np.isnat(values)
    if not outside.any():
        return values.astype(object)
    result = np.empty(values.shape, dtype=object)
    result[~outside] = values[~outside].astype(object)
    far = values[outside]
    if step != 1:  # pandas cannot compare a label with a multiple like 2D
        limit = np.iinfo(np.int64).max // step
        if (np.abs(ticks[outside]) <= limit).all():
            far = far.astype(f"{values.dtype.kind}8[{unit}]")
    result[outside] = list(far)
    return result


def _pandas_array(
    X: pd.Series | pd.DataFrame,
    dtype: type | None,
    *,
    fitting: bool,
) -> AnyArray:
    """Keep the original labels when pandas would change their precision."""
    if isinstance(X, pd.Series):
        narrow = not fitting and X.dtype.type in (np.float16, np.float32)
        if dtype is object and (narrow or isinstance(X.dtype, pd.CategoricalDtype)):
            # Categorical.to_numpy may round integers.
            return (
                as_array(column_values(X, keep_integers=False), object)
                if narrow
                else np.asarray(X.array.astype(object))
            )
        values = X.to_numpy(dtype=dtype)
        if (
            values.dtype == np.float64
            and getattr(X.dtype, "categories", X).dtype.kind in "iu"
            and (abs(values) >= 2**53).any()
        ):
            return np.asarray(X.array.astype(object))
        return values

    if dtype is object:  # to_numpy may round the integers of a lone category column
        return (X.astype(object) if X.shape[1] == 1 else X).to_numpy(dtype=object)
    types = {getattr(getattr(t, "categories", t), "dtype", t) for t in X.dtypes}
    if len(types) > 1 and all(t.kind in "mM" for t in types):
        return X.to_numpy(dtype=object)  # a finer date unit may not hold them
    with np.errstate(invalid="ignore"):  # pandas casts the missing value
        arr = X.to_numpy()
    if arr.dtype.kind in "iub" and X.isna().to_numpy().any():
        arr = X.to_numpy(dtype=float)
    return arr


def _unmask(values: AnyArray) -> AnyArray:
    """Replace embedded NumPy masks without writing to the caller's array."""
    if values.dtype == object:
        values = cast("ObjectArray", values)
        masked: object = np.ma.masked
        for cell in values.flat:
            if cell is masked:
                cells = (np.nan if v is masked else v for v in values.flat)
                return np.fromiter(cells, dtype=object, count=values.size).reshape(
                    values.shape,
                )
    return values


def as_array(
    X: DataFrameOrArray | Record,
    dtype: type | None = None,
    *,
    fitting: bool = False,
) -> AnyArray:
    """Convert data to a NumPy array, keeping a missing value in a categorical column.

    Masked cells become NaN. In object arrays, so does an explicit ``np.ma.masked``.

    Args:
        X (DataFrameOrArray | Record): the data.
        dtype (type | None): object for an array of objects, or None to keep the dtype.
        fitting (bool): give the encoder Python floats when learning labels.

    Returns:
        AnyArray: the values of ``X``.

    """
    if isinstance(X, (pd.Series, pd.DataFrame)):
        return _unmask(_pandas_array(X, dtype, fitting=fitting))
    if is_sequence(X):
        X = [
            as_array(r, dtype, fitting=fitting)[()]
            if isinstance(r, (MaskedArray, memoryview, pd.Series))
            or (isinstance(r, np.ndarray) and loses_type(r.dtype, fitting=fitting))
            else r
            for r in X
        ]
        if dtype is None:
            X = cast("list[Any]", X)
            kinds = {*map(type, X)}
            rows = {
                t
                for t in kinds
                if issubclass(t, Sequence) and not issubclass(t, (str, bytes))
            }
            if rows:
                cells = chain.from_iterable(row for row in X if type(row) in rows)
                kinds.update(map(type, cells))
            if any(issubclass(t, (np.ndarray, pd.Series, pd.Index)) for t in kinds):
                kinds.update(row.dtype.type for row in X if hasattr(row, "dtype"))
            if type(np.ma.masked) in kinds:
                # Let NumPy infer the same dtype as for codes with a missing value.
                X = [
                    [np.nan if v is np.ma.masked else v for v in row]
                    if type(row) in rows
                    else row
                    for row in X
                ]
            # Keep mixed time units and avoid padding text to the longest label.
            if any(
                issubclass(t, (str, bytes, np.datetime64, np.timedelta64))
                for t in kinds
            ):
                dtype = object
    if isinstance(X, MaskedArray):
        kept = as_array(
            X.data,
            dtype if X.dtype.kind in "biufc" else object,
            fitting=fitting,
        )
        return np.where(X.mask, np.nan, kept) if X.mask.any() else kept
    native = buffer_array(X) if isinstance(X, memoryview) else X
    if (
        dtype is object
        and isinstance(native, np.ndarray)
        and loses_type(native.dtype, fitting=fitting)
    ):
        if (
            native.dtype.kind in "mM"
            and (objects := _calendar_objects(native)) is not None
        ):
            return objects
        cells_in_order = cast("Iterable[np.generic]", native.flat)
        values = np.fromiter(cells_in_order, dtype=object, count=native.size)
        return values.reshape(native.shape)
    try:
        arr = np.asarray(native, dtype=dtype)
    except ValueError:  # a label may be a tuple
        arr = np.asarray(native, dtype=object)
    if isinstance(native, np.ndarray) and not native.dtype.hasobject:
        return arr
    return _unmask(arr)


def column_values(series: pd.Series, *, keep_integers: bool) -> AnyArray:
    """Keep integer and float precision beside a missing value."""
    if isinstance(series.dtype, pd.SparseDtype) and series.dtype.type in (
        np.float16,
        np.float32,
    ):
        # A sparse fill value can be more precise than the stored entries.
        return np.fromiter(series.array, dtype=object, count=len(series))
    values = series.to_numpy()
    if keep_integers and values.dtype == np.float64 and series.dtype.kind != "f":
        return series.astype(object).to_numpy()
    return _unmask(values)


def to_array(
    record: Record,
) -> ObjectArray:
    """Convert a record to a flat NumPy array of dtype object.

    Args:
        record (Record): feature values.

    Returns:
        ObjectArray: A flat array of feature values with dtype object.

    """
    if isinstance(record, pd.DataFrame):
        if len(record) == 1 and any(
            t.type in (np.float16, np.float32) for t in record.dtypes
        ):
            at = record.iat
            cells = (at[0, j] for j in range(record.shape[1]))
            return np.fromiter(cells, dtype=object)
        return np.asarray(record.to_numpy(dtype=object)).ravel()
    return np.asarray(as_array(record, object), dtype=object).ravel()


def _row_buffers(frame: pd.DataFrame) -> Iterable[AnyArray]:
    """Expose the column views, including separate masks for nullable numbers."""
    for _, column in frame.items():  # noqa: PERF102
        values = column.array
        if isinstance(values, pd.Categorical):
            yield values.codes
        elif isinstance(
            values,
            (pd.arrays.IntegerArray, pd.arrays.BooleanArray, pd.arrays.FloatingArray),
        ):
            yield np.ma.getdata(values)
            yield np.asarray(np.ma.getmask(values))
        else:
            yield np.asarray(getattr(values, "asi8", values))


def _single_block(frame: pd.DataFrame) -> object:
    """Return the sole data block when a pandas row can be a view."""
    blocks = getattr(getattr(frame, "_mgr", None), "arrays", None)
    return blocks[0] if blocks and len(blocks) == 1 else None


def row_buffers(a: pd.DataFrame, b: pd.DataFrame) -> list[tuple[AnyArray, AnyArray]]:
    """Pair views only when both frames interpret the stored values the same way."""
    if not a.dtypes.equals(b.dtypes) or any(
        isinstance(x, pd.CategoricalDtype) and not x.categories.equals(y.categories)
        for x, y in zip(a.dtypes, b.dtypes, strict=True)
    ):
        return []
    if all(isinstance(_single_block(f), np.ndarray) for f in (a, b)):
        return [(a.to_numpy(copy=False), b.to_numpy(copy=False))]
    return list(zip(_row_buffers(a), _row_buffers(b), strict=True))


def row_name(label: Any) -> tuple[type, object]:
    """Keep 1, True and '1' distinct without formatting row labels."""
    if isinstance(label, tuple):
        return type(label), tuple(map(row_name, label))
    # pandas can give the same index entry as a Python or NumPy scalar.
    if isinstance(label, np.generic) and label.dtype.kind in "biufcSU":
        label = label.item()
    if isinstance(label, datetime):
        return type(label), (label, label.fold)
    if not pd.api.types.is_scalar(label):
        return type(label), id(label)
    return type(label), None if _isna(label) else label


def is_row_array(value: object) -> TypeGuard[AnyArray]:
    """Limit row indexing to arrays with known view semantics."""
    return type(value) in (np.ndarray, np.memmap, MaskedArray)


def _record_view(value: object) -> object:
    """Compare a single row with a vector without dropping its mask or name."""
    if is_sequence(value) and len(value) == 1:
        row = value[0]
        if is_sequence(row) or (
            isinstance(row, (np.ndarray, pd.Series, memoryview)) and row.ndim == 1
        ):
            value = row
    if isinstance(value, memoryview):
        value = buffer_array(value)
    if is_row_array(value) and value.ndim == TABLE_NDIM and len(value) == 1:
        return value[0]
    return value


def is_same(a: object, b: object, *, record: bool = False) -> bool:
    """Tell whether both are one object, or one part of an array."""
    if record and (a is not b or isinstance(a, tuple)):
        a, b = _record_view(a), _record_view(b)
        if type(a) is pd.Series and type(b) is pd.DataFrame:
            a, b = b, a
        if (
            type(a) is pd.DataFrame
            and type(b) is pd.Series
            and len(a) == 1
            and _single_block(a) is not None
        ):
            a = a.iloc[0]
    if a is b:  # two records may share one tuple, None or NaN
        return hasattr(a, "__setitem__") and a is not np.ma.masked
    if type(a) is pd.DataFrame and type(b) is pd.DataFrame and len(a) == len(b) == 1:
        columns = row_buffers(a, b)
        return (
            bool(columns)
            and row_name(a.index[0]) == row_name(b.index[0])
            and all(is_same(x, y) for x, y in columns)
        )
    if type(a) is pd.Series and type(b) is pd.Series:
        return is_same(a.to_numpy(), b.to_numpy()) and (
            a.name is b.name or row_name(a.name) == row_name(b.name)
        )
    if type(a) is MaskedArray and type(b) is MaskedArray:
        return is_same(a.data, b.data) and (a.mask is b.mask or is_same(a.mask, b.mask))
    if type(a) is np.memmap:
        a = np.asarray(a)
    if type(b) is np.memmap:
        b = np.asarray(b)
    if type(a) is np.ndarray and type(b) is np.ndarray and np.may_share_memory(a, b):
        # A read-only view or a different step on a singleton axis visits the same cells.
        return (
            a.ctypes.data == b.ctypes.data
            and a.shape == b.shape
            and a.dtype == b.dtype
            and a.squeeze().strides == b.squeeze().strides
        )
    return False


def _time_label(value: Any, *, lookup: bool) -> object:
    """Expand units such as 2D before pandas compares the label."""
    original = value
    if isinstance(value, (np.datetime64, np.timedelta64)):
        unit, step = np.datetime_data(value.dtype)
        if step != 1 or unit in PER_NS:
            ticks = int(value.astype(np.int64)) * step
            if unit in PER_NS and not ticks % PER_NS[unit]:
                ticks //= PER_NS[unit]
                unit = "ns"
            if abs(ticks) > np.iinfo(np.int64).max:  # includes the NaT sentinel
                if lookup:
                    return None
                msg = f"Time label exceeds int64 in {unit}. Use a coarser unit."
                raise ValueError(msg)
            if unit in PER_NS:
                return value
            value = np.int64(ticks).view(f"{value.dtype.kind}8[{unit}]")
        if isinstance(value, np.timedelta64) and unit in ("M", "Y"):
            return DurationLabel(calendar=True, value=value)
    with suppress(ValueError, OverflowError):  # outside the pandas range
        if isinstance(value, (timedelta, np.timedelta64)):
            return pd.Timedelta(value)
        day = pd.Timestamp(value)
        day = day if day.tz is None else day.tz_convert("UTC")
        if MINYEAR <= day.year <= MAXYEAR:
            return day
        if day.tz is None:
            original = day.asm8
    return original


def _as_label(value: Any, *, lookup: bool = False) -> object:
    """Give a label the form its equals have."""
    if isinstance(value, (date, np.datetime64, timedelta, np.timedelta64)):
        return _time_label(value, lookup=lookup)
    with suppress(ValueError, OverflowError):
        if isinstance(value, (Decimal, Fraction)):
            number = float(value)
            number = int(value) if number.is_integer() else number
            return number if value in (Decimal(str(number)), number) else value
        if isinstance(value, bytes):
            value = value.decode()
    return value


def as_labels(
    values: AnyArray,
    kinds: type | tuple[type, ...] = _MANY_FORMS,
    *,
    lookup: bool = False,
    separate_durations: bool = False,
) -> AnyArray:
    """Give equal labels of the given kinds one form."""
    if (
        values.dtype.str.endswith("[ns]")
        and kinds is _MANY_FORMS
        and not separate_durations
    ):
        where, dates = pd.factorize(values, use_na_sentinel=False)
        return pd.Series(dates).to_numpy(dtype=object)[where]
    types = {*map(type, values)}
    if not any(issubclass(t, kinds) for t in types):
        return values
    forms = (_as_label(v, lookup=lookup) if isinstance(v, kinds) else v for v in values)
    labels = np.fromiter(forms, dtype=object)
    if (
        not lookup
        and kinds is _MANY_FORMS
        and any(issubclass(t, (np.timedelta64, timedelta)) for t in types)
    ):
        separate_durations |= any(
            issubclass(t, (int, float, np.number, np.bool_, Decimal, Fraction))
            for t in types - {np.timedelta64}
        ) or (
            np.timedelta64 in types
            and any(isinstance(v, DurationLabel) for v in labels)
        )
    if separate_durations:
        # Decide before deduplication: 12 months and 1 year compare equal.
        first = labels[0] if labels.size else None
        if (
            not lookup
            and isinstance(first, DurationLabel)
            and first.calendar
            and all(
                isinstance(v, DurationLabel) and v.value.dtype == first.value.dtype
                for v in labels
            )
        ):
            for i, v in enumerate(labels):
                labels[i] = DurationLabel(calendar=True, value=v.value, use_count=True)
            return labels
        for i, v in enumerate(labels):
            labels[i] = duration_label(v)
    return labels
