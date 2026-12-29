# Copyright (c) 2025 - 2026 the gower-metric developers
# SPDX-License-Identifier: MIT

import numpy as np
import pandas as pd

from gower_metric._typing import AnyArray, DataFrameOrArray, ObjectArray, Record


def as_array(
    X: DataFrameOrArray | Record,
    dtype: type | None = None,
) -> AnyArray:
    """Convert data to a NumPy array, keeping a missing value in a categorical column.

    Args:
        X (DataFrameOrArray | Record): the data.
        dtype (type | None): object for an array of objects, or None to keep the dtype.

    Returns:
        AnyArray: the values of ``X``.

    """
    if isinstance(X, pd.DataFrame):
        if dtype is object:  # to_numpy may round the integers of a lone category column
            return (X.astype(object) if X.shape[1] == 1 else X).to_numpy(dtype=object)
        with np.errstate(invalid="ignore"):  # pandas casts the missing value
            arr = X.to_numpy()
        if arr.dtype.kind in "iub" and X.isna().to_numpy().any():
            return X.to_numpy(dtype=float)
        return arr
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
    if isinstance(record, np.ndarray):
        return np.asarray(record.flatten(), dtype=object)
    if isinstance(record, (pd.Series, pd.DataFrame)):
        return np.asarray(record.to_numpy(dtype=object)).ravel()
    return np.asarray(record, dtype=object)
