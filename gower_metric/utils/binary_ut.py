# Copyright (c) 2027 the gower-metric developers
# SPDX-License-Identifier: MIT

from collections.abc import Sequence

import numpy as np
import pandas as pd

from gower_metric._typing import BinaryMetadata, FloatDType, ObjectArray, ValueOrder
from gower_metric.core.config import (
    MAX_BINARY_UNIQUE_VALUES,
    DurationLabel,
    check_binary_values,
)
from gower_metric.utils.to_array import as_labels
from gower_metric.utils.transforms.encoding import label_codes


def _is_presence_coding(values: object) -> bool:
    """Whether every value is 0/1 or False/True, so presence is unambiguous."""
    vals = list(np.asarray(values, dtype=object).ravel())
    if any(isinstance(v, (str, bytes)) for v in vals):
        return False
    try:
        return all(v in (0, 1) for v in vals)
    except TypeError:  # pragma: no cover - unorderable objects
        return False


def fit_binary_features(
    arr: ObjectArray,
    binary_indices: list[int],
    binary_value_order: ValueOrder = None,
    *,
    data_type: FloatDType = np.float32,
    asymmetric: bool = False,
    col_names: Sequence[object] | None = None,
) -> dict[int, BinaryMetadata]:
    """Fit binary features metadata.

    Args:
        arr (ObjectArray): Input data array.
        binary_indices (list[int]): Indices of binary features.
        binary_value_order (ValueOrder): Optional pairs of labels for selected
            columns. Both labels are valid even if only one occurs in training.
            Other columns use 0/1 or False/True for asymmetric features and
            the observed labels for symmetric features.
        asymmetric (bool): Whether these are asymmetric (presence/absence) features.
        data_type (FloatDType): Precision of the stored codes.
        col_names (Sequence[object] | None): Column names, for error messages.

    Returns:
        dict[int, BinaryMetadata]: Metadata for binary features, including:
            - mapping: dict mapping values to their codes in binary order
            - is_explicit_order: bool indicating if explicit order was used

    Raises:
        ValueError: If a binary column has more than 2 unique values, or if training data
            contains values not in binary_value_order when explicit ordering is used.

    """
    binary_metadata: dict[int, BinaryMetadata] = {}

    for j in binary_indices:
        col = arr[:, j]
        non_null_mask = ~pd.isna(col)
        present = col[non_null_mask]

        if binary_value_order is not None and j in binary_value_order:
            order = np.fromiter(binary_value_order[j], dtype=object)
            expected_vals = [*as_labels(order)]
            valid_values = as_labels(
                present,
                separate_durations=any(
                    isinstance(v, DurationLabel) for v in expected_vals
                ),
            )
            kind = "binary_asymmetric" if asymmetric else "binary_symmetric"
            check_binary_values(kind, j, expected_vals)

            unexpected = set(valid_values) - set(expected_vals)
            if unexpected:
                msg = (
                    f"Binary feature at index {j} contains unexpected values: "
                    f"{unexpected}. Expected values: {expected_vals}"
                )
                raise ValueError(msg)

            mapping = label_codes(expected_vals, data_type)

            binary_metadata[j] = {"mapping": mapping, "is_explicit_order": True}
            continue

        unique_vals = np.fromiter(dict.fromkeys(as_labels(present)), dtype=object)
        if len(unique_vals) > MAX_BINARY_UNIQUE_VALUES:
            msg = (
                f"Binary feature at index {j} has more than {MAX_BINARY_UNIQUE_VALUES} "
                f"unique values: {unique_vals}. "
                f"Gower metric expects at most {MAX_BINARY_UNIQUE_VALUES} "
                "unique values for binary features."
            )
            raise ValueError(msg)
        try:
            unique_vals = np.sort(unique_vals)
        except TypeError as error:
            kind = "asymmetric" if asymmetric else "symmetric"
            msg = (
                f"Binary feature at index {j} holds values that cannot be put in "
                f"order: {unique_vals}. Use values of one type, or declare both in "
                f"binary_{kind}_value_order."
            )
            raise ValueError(msg) from error

        if asymmetric:
            if not _is_presence_coding(unique_vals):
                name = repr(col_names[j]) if col_names is not None else f"at index {j}"
                observed = list(unique_vals)
                msg = (
                    f"Asymmetric binary feature {name} is coded as {observed}, so it "
                    "is not clear which value means 'present'. Code it 0/1 or "
                    "False/True (not as text), or declare [absent, present] in "
                    "binary_asymmetric_value_order."
                )
                raise ValueError(msg)
            binary_metadata[j] = {
                "mapping": {0: 0.0, 1: 1.0},
                "is_explicit_order": False,
            }

        else:
            mapping = label_codes(unique_vals, data_type)
            binary_metadata[j] = {"mapping": mapping, "is_explicit_order": False}

    return binary_metadata
