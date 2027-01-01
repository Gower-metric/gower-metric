# Copyright (c) 2027 the gower-metric developers
# SPDX-License-Identifier: MIT

import numpy as np
import pandas as pd

from gower_metric._typing import AnyArray, BinaryMetadata, FloatArray, FloatDType
from gower_metric.core.config import MAX_BINARY_UNIQUE_VALUES, duration_label
from gower_metric.core.exceptions import _warn_user
from gower_metric.utils.transforms.encoding import (
    find_codes,
    label_list,
    label_repr,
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

    Use numeric labels as their own codes. For other labels use the fitted
    mapping. Handle unseen values according to ``handle_unseen``.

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
        mapped to their fitted codes or ``np.nan``.

    Raises:
        ValueError: If an unseen value is encountered and *handle_unseen* is
            ``"error"``.

    """
    mapping = metadata["mapping"]
    is_explicit = metadata.get("is_explicit_order", False)

    matched = pd.isna(col)
    transformed_col = np.full(col.shape[0], np.nan, dtype=float)
    numbers = own_codes(mapping)
    if numbers and col.dtype.kind in "biuf":
        # a quick way for labels that float64 holds
        for code in numbers.values():
            if abs(code) < 2**53:
                transformed_col[col == np.float64(code)] = code
        matched |= ~np.isnan(transformed_col)
    codes = numbers or mapping
    labels = sorted_labels(codes)
    transformed_col[~matched] = find_codes(col[~matched], codes, labels, data_type)
    matched |= ~np.isnan(transformed_col)

    if not is_explicit and handle_unseen == "error" and col.dtype.kind not in "mM":
        values = col[~matched]
        fitted_vals = set(mapping.keys())
        try:
            unique = set(
                map(duration_label, values)
                if values.dtype == object
                else np.unique(values),
            )
            unseen_vals = unique - fitted_vals
        except (TypeError, ValueError, OverflowError):  # report the first below
            unseen_vals = set()
        total_unique = len(fitted_vals) + len(unseen_vals)

        if total_unique > MAX_BINARY_UNIQUE_VALUES:
            if binary_type == "binary_asymmetric":
                subject = (
                    f"Binary asymmetric column {col_idx}, counting both valid codes,"
                )
                source = "valid codes"
            else:
                subject = f"Binary symmetric column {col_idx}"
                source = "fitted"
            msg = (
                f"{subject} has {total_unique} unique values total "
                f"({source}: {label_list(fitted_vals, sort=True)}, "
                f"unseen: {label_list(unseen_vals, sort=True)}). "
                f"Binary features must have at most {MAX_BINARY_UNIQUE_VALUES} values. "
                f"Set handle_unseen_{binary_type} to 'missing' or 'warning' to count other values as missing, "
                f"use {binary_type}_value_order to explicitly define the expected binary values, "
                "or change the feature type if this is not actually a binary feature."
            )
            raise ValueError(msg)

    if handle_unseen != "missing" and not matched.all():
        broken = (
            f"violates {binary_type}_value_order"
            if is_explicit
            else "not found in fitted binary mapping"
        )
        unseen = pd.Series(col[~matched][:1], dtype=object)[0]
        unseen_msg = (
            f"Value {label_repr(unseen)} in column {col_idx} {broken}. "
            f"Expected one of {label_list(mapping)}."
        )
        if handle_unseen == "error":
            raise ValueError(unseen_msg)
        _warn_user(
            f"{unseen_msg} Only the first unseen value is shown. "
            "Treating as missing (np.nan).",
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
