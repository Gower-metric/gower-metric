# Copyright (c) 2025 - 2026 the gower-metric developers
# SPDX-License-Identifier: MIT

from collections.abc import Sequence
from contextlib import suppress
from datetime import MAXYEAR, MINYEAR, date, timedelta
from decimal import Decimal
from fractions import Fraction
from itertools import chain
from typing import Any

import numpy as np
import pandas as pd
from numpy.ma import MaskedArray

from gower_metric._typing import AnyArray, DataFrameOrArray, ObjectArray, Record

_MANY_FORMS = (date, np.datetime64, timedelta, np.timedelta64, Decimal, Fraction)


def as_array(
    X: DataFrameOrArray | Record,
    dtype: type | None = None,
) -> AnyArray:
    """Convert data to a NumPy array, keeping a missing value in a categorical column.

    A masked cell of a NumPy masked array becomes NaN.

    Args:
        X (DataFrameOrArray | Record): the data.
        dtype (type | None): object for an array of objects, or None to keep the dtype.

    Returns:
        AnyArray: the values of ``X``.

    """
    if isinstance(X, pd.DataFrame):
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
    if isinstance(X, (list, tuple)):
        X = [
            as_array(r, dtype)[()] if isinstance(r, (MaskedArray, memoryview)) else r
            for r in X
        ]
        if dtype is None:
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
            if any(issubclass(t, (str, bytes)) for t in kinds):
                dtype = object  # a text array pads every cell to the longest label
    if isinstance(X, MaskedArray):
        kept = as_array(X.data, dtype if X.dtype.kind in "biufc" else object)
        return np.where(X.mask, np.nan, kept) if X.mask.any() else kept
    try:
        return np.asarray(X, dtype=dtype)
    except ValueError:  # a label may be a tuple
        return np.asarray(X, dtype=object)


def column_values(series: pd.Series, *, keep_integers: bool) -> AnyArray:
    """Keep integers beside a missing value when rounding could change them."""
    values = series.to_numpy()
    if keep_integers and values.dtype == np.float64 and series.dtype.kind != "f":
        return series.astype(object).to_numpy()
    return values


def to_array(
    record: Record,
) -> ObjectArray:
    """Convert a record to a flat NumPy array of dtype object.

    Args:
        record (Record): feature values.

    Returns:
        ObjectArray: 1D array of feature values, with original dtype preserved.

    """
    if isinstance(record, (pd.Series, pd.DataFrame)):
        return np.asarray(record.to_numpy(dtype=object)).ravel()
    return np.asarray(as_array(record, object), dtype=object).ravel()


def is_same(a: object, b: object) -> bool:
    """Tell whether both are one object, or one part of an array."""
    if a is b:  # two records may share one tuple, None or NaN
        return hasattr(a, "__setitem__") and a is not np.ma.masked
    if type(a) is type(b) is pd.Series and str(a.name) == str(b.name):
        a, b = a.to_numpy(), b.to_numpy()
    if type(a) is type(b) is np.ndarray and np.may_share_memory(a, b):
        return a.__array_interface__ == b.__array_interface__
    return False


def _as_label(value: Any) -> object:
    """Give a label the form its equals have."""
    with suppress(ValueError, OverflowError):  # too large, in months or not text
        if isinstance(value, (date, np.datetime64)):
            day = pd.Timestamp(value)
            day = day if day.tz is None else day.tz_convert("UTC")
            if MINYEAR <= day.year <= MAXYEAR:
                return day
            return day.asm8 if day.tz is None else value
        if isinstance(value, (timedelta, np.timedelta64)):
            return pd.Timedelta(value)
        if isinstance(value, (Decimal, Fraction)):
            number = float(value)
            number = int(value) if number.is_integer() else number
            return number if value in (Decimal(str(number)), number) else value
        if isinstance(value, bytes):
            return value.decode()
    return value


def as_labels(
    values: AnyArray,
    kinds: type | tuple[type, ...] = _MANY_FORMS,
) -> AnyArray:
    """Give equal labels of the given kinds one form."""
    if not any(issubclass(t, kinds) for t in {*map(type, values)}):
        return values
    forms = (_as_label(v) if isinstance(v, kinds) else v for v in values)
    return np.fromiter(forms, dtype=object)
