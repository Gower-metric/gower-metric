# Copyright (c) 2025 - 2026 the gower-metric developers
# SPDX-License-Identifier: MIT

import warnings
from contextlib import suppress
from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd

from gower_metric._typing import AnyArray, BinaryMetadata, FloatArray, FloatDType
from gower_metric.utils.binary_ut import MAX_BINARY_UNIQUE_VALUES
from gower_metric.utils.transforms.encoding import (
    find_codes,
    own_codes,
    sorted_labels,
)


def _transform_binary(
    col: AnyArray,
    col_idx: int,
    metadata: BinaryMetadata,
    handle_unseen: str,
    binary_type: str,
    data_type: FloatDType,
) -> FloatArray:
    """Transform a binary feature column into its numeric representation.

    Maps each value to 0.0 or 1.0 based on the fitted mapping, and handles
    missing values (``NaN``) and unseen values according to ``handle_unseen``.

    Args:
        col (AnyArray): 1-D array of raw values for a single column.
        col_idx (int): Column index, used in error and warning messages.
        metadata (BinaryMetadata): Fitted metadata produced by
            :func:`~gower_metric.utils.binary_ut.fit_binary_features`, containing
            ``"mapping"`` and ``"is_explicit_order"`` keys.
        handle_unseen (str): Strategy for unseen values — ``"error"``,
            ``"warning"``, or ``"missing"``.
        binary_type (str): The binary feature type name (e.g. ``"binary_asymmetric"``).
        data_type (FloatDType): Precision the codes are stored in.

    Returns:
        FloatArray: 1-D float array of the same length as *col*, with values
        mapped to 0.0, 1.0, or ``np.nan``.

    Raises:
        ValueError: If an unseen value is encountered and *handle_unseen* is
            ``"error"``.

    """
    mapping = metadata["mapping"]
    is_explicit = metadata.get("is_explicit_order", False)

    matched = pd.isna(col)
    is_date = col.dtype.kind in "mM"
    transformed_col = np.full(col.shape[0], np.nan, dtype=float)
    numbers = own_codes(mapping)
    # NumPy counts a span of time as an integer
    plain = not is_date and not any(isinstance(v, np.timedelta64) for v in mapping)
    if numbers and plain:
        if col.dtype.kind in "biuf":  # a quick way for labels that float64 holds
            for code in numbers.values():
                if abs(code) < 2**53:
                    transformed_col[col == np.float64(code)] = code
            matched |= ~np.isnan(transformed_col)
        try:
            transformed_col[~matched] = find_codes(
                col[~matched],
                numbers,
                sorted_labels(numbers),
                data_type,
            )
        except TypeError:  # a list or a dict in a cell
            plain = False
        matched |= ~np.isnan(transformed_col)

    if not is_explicit and handle_unseen == "error" and not is_date:
        values = col[~matched]
        unique_transform_vals = set(
            values if values.dtype == object else np.unique(values),
        )
        fitted_vals = set(mapping.keys())
        unseen_vals = unique_transform_vals - fitted_vals
        total_unique = len(fitted_vals) + len(unseen_vals)

        if total_unique > MAX_BINARY_UNIQUE_VALUES:
            short_type = binary_type.replace("binary_", "")
            msg = (
                f"Binary {short_type} column {col_idx} has {total_unique} unique values total "
                f"(fitted: {sorted(fitted_vals, key=str)}, "
                f"unseen: {sorted(unseen_vals, key=str)}). "
                f"Binary features must have at most {MAX_BINARY_UNIQUE_VALUES} values. "
                f"Set handle_unseen_{binary_type} to 'missing' or 'warning' to count other values as missing, "
                f"use {binary_type}_value_order to explicitly define the expected binary values, "
                "or change the feature type if this is not actually a binary feature."
            )
            raise ValueError(msg)

    # each label as it is, then in its pandas form, equal to a date in any unit
    for as_pandas in () if numbers and plain else (is_date, True):
        for label, code in (numbers or mapping).items():
            rest = np.flatnonzero(~matched)
            v: Any = label
            if not rest.size:
                break
            if as_pandas:
                with suppress(ValueError):  # a date or span too long for pandas
                    if isinstance(label, (date, np.datetime64)):
                        v = pd.Timestamp(label)
                    elif isinstance(label, (timedelta, np.timedelta64)):
                        v = pd.Timedelta(label)
                    else:
                        continue
            elif not numbers and not isinstance(label, np.datetime64):
                # boxed, or NumPy would unpack a tuple and cut a zero byte
                v = np.fromiter([label], dtype=object)
            found = rest[col[rest] == v]
            transformed_col[found] = code
            matched[found] = True

    if handle_unseen != "missing" and not matched.all():
        broken = (
            f"violates {binary_type}_value_order"
            if is_explicit
            else "not found in fitted binary mapping"
        )
        unseen = pd.Series(col[~matched][:1], dtype=object)[0]
        unseen_msg = (
            f"Value {unseen!r} in column {col_idx} {broken}. "
            f"Expected one of {list(mapping.keys())}."
        )
        if handle_unseen == "error":
            raise ValueError(unseen_msg)
        warnings.warn(
            f"{unseen_msg} Treating as missing (np.nan).",
            UserWarning,
            stacklevel=3,
        )

    return transformed_col


def transform_binary_asymmetric(
    col: AnyArray,
    col_idx: int,
    metadata: BinaryMetadata,
    handle_unseen: str,
    data_type: FloatDType = np.float64,
) -> FloatArray:
    """Transform a binary asymmetric feature column into its numeric representation."""
    return _transform_binary(
        col,
        col_idx,
        metadata,
        handle_unseen,
        "binary_asymmetric",
        data_type,
    )


def transform_binary_symmetric(
    col: AnyArray,
    col_idx: int,
    metadata: BinaryMetadata,
    handle_unseen: str,
    data_type: FloatDType = np.float64,
) -> FloatArray:
    """Transform a binary symmetric feature column into its numeric representation."""
    return _transform_binary(
        col,
        col_idx,
        metadata,
        handle_unseen,
        "binary_symmetric",
        data_type,
    )
