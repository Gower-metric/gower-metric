# Copyright (c) 2025 - 2026 the gower-metric developers
# SPDX-License-Identifier: MIT

import numpy as np
import pandas as pd
from numpy.ma import MaskedArray

from gower_metric._typing import AnyArray, DataFrameOrArray, ObjectArray, Record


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
        X = [as_array(r, dtype)[()] if isinstance(r, MaskedArray) else r for r in X]
    if isinstance(X, MaskedArray):
        kept = as_array(X.data, dtype if X.dtype.kind in "biufc" else object)
        return np.where(X.mask, np.nan, kept) if X.mask.any() else kept
    try:
        return np.asarray(X, dtype=dtype)
    except ValueError:  # a label may be a tuple
        return np.asarray(X, dtype=object)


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
