# Copyright (c) 2027 the gower-metric developers
# SPDX-License-Identifier: MIT

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.preprocessing import OrdinalEncoder

from gower_metric._typing import (
    AnyArray,
    FittedEncoder,
    FloatDType,
    ObjectArray,
    ValueOrder,
)
from gower_metric.utils.to_array import as_labels
from gower_metric.utils.transforms.encoding import (
    _code_mapping,
    _number,
    fit_labels,
    own_codes,
)


def _fit_encoder(
    column: AnyArray,
    data_type: FloatDType,
    handle_unseen: str,
    categories: list[Sequence[object]] | None = None,
) -> FittedEncoder:
    """Build and fit the encoder for one column.

    Args:
        column (AnyArray): The column's values, missing ones removed.
        data_type (FloatDType): Data type for the encoder output.
        handle_unseen (str): 'error' makes an unseen category an error; any
            other strategy encodes it as NaN for the caller to deal with.
        categories (list[Sequence[object]] | None): The levels to code, in
            order, or None to learn the categories from the data.

    Returns:
        FittedEncoder: The fitted encoder.

    """
    options: dict[str, object] = {"dtype": data_type}
    if categories is not None:
        options["categories"] = categories
    if handle_unseen == "error":
        options["handle_unknown"] = "error"
    else:
        options["handle_unknown"] = "use_encoded_value"
        options["unknown_value"] = np.nan
    encoder = OrdinalEncoder(**options)  # type: ignore[no-untyped-call]
    try:
        encoder.fit(column.reshape(-1, 1))
    except OverflowError:
        if categories is not None:
            raise
        # Some scikit-learn versions convert integers to float when checking for NaN.
        for value in column:
            if isinstance(value, int):
                _number(value)
        raise
    if encoder.categories_[0].ndim > 1:  # NumPy unpacks tuples of one length
        encoder.categories_ = [np.fromiter(sorted(set(column)), dtype=object)]
    fitted: FittedEncoder = encoder
    _code_mapping(fitted)  # stored now, so that transform changes nothing
    return fitted


def fit_nominal_features(
    X: ObjectArray,
    nominal_indices: list[int],
    data_type: FloatDType = np.float32,
    handle_unseen: str = "error",
) -> dict[int, FittedEncoder]:
    """Fit OrdinalEncoders for categorical nominal features.

    Args:
        X (ObjectArray): The input data array.
        nominal_indices (list[int]): Indices of nominal columns.
        data_type (FloatDType): Data type for the encoder output.
        handle_unseen (str): Strategy for handling unseen categories ('error', 'warning', 'missing').

    Returns:
        dict[int, FittedEncoder]: A dictionary mapping column index to the fitted encoder.

    """
    nominal_metadata: dict[int, FittedEncoder] = {}
    for j in nominal_indices:
        col = X[:, j]
        col_clean = col[~pd.isna(col)]

        # no observed value: no encoder, the column is excluded
        if col_clean.size == 0:
            continue

        labels = fit_labels(col_clean)
        if labels is not col_clean and (own := own_codes(labels)):
            with np.errstate(over="ignore"):
                if len({data_type(code) for code in own.values()}) < len(own):
                    labels = col_clean  # data_type cannot tell these numbers apart
        nominal_metadata[j] = _fit_encoder(labels, data_type, handle_unseen)
    return nominal_metadata


def fit_ordinal_features(
    X: ObjectArray,
    ordinal_indices: list[int],
    ordered_values: ValueOrder,
    data_type: FloatDType = np.float32,
    handle_unseen: str = "error",
) -> dict[int, FittedEncoder]:
    """Fit OrdinalEncoders for categorical ordinal features.

    Args:
        X (ObjectArray): The input data array.
        ordinal_indices (list[int]): Indices of ordinal columns.
        ordered_values (ValueOrder): Dictionary defining order for each column.
        data_type (FloatDType): Data type for the encoder output.
        handle_unseen (str): Strategy for handling unseen categories ('error', 'warning', 'missing').

    Returns:
        dict[int, FittedEncoder]: A dictionary mapping column index to the fitted encoder.

    Raises:
        ValueError: If ordered_values is None for an ordinal column.
        KeyError: If the mapping has no entry for an ordinal column.

    """
    ordinal_metadata: dict[int, FittedEncoder] = {}
    for j in ordinal_indices:
        col = as_labels(X[:, j], bytes)
        if ordered_values is None:  # pragma: no cover
            msg = "Categorical ordinal values order is missing"
            raise ValueError(msg)

        col_clean = col[~pd.isna(col)]

        # no observed value: the declared levels stand in
        if col_clean.size == 0:
            col_clean = np.asarray(ordered_values[j], dtype=object)

        ordinal_metadata[j] = _fit_encoder(
            col_clean,
            data_type,
            handle_unseen,
            [ordered_values[j]],
        )
    return ordinal_metadata
