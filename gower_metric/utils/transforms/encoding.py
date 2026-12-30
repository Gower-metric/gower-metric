# Copyright (c) 2025 - 2026 the gower-metric developers
# SPDX-License-Identifier: MIT

from collections.abc import Container, Iterable
from contextlib import suppress
from itertools import repeat
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from gower_metric._typing import AnyArray, FittedEncoder, FloatArray, FloatDType
from gower_metric.utils.to_array import as_labels

if TYPE_CHECKING:
    from gower_metric.core.metric import Gower

_MAPPING_ATTR = "_gower_code_mapping"
_LABELS_ATTR = "_gower_sorted_labels"
_NUMBERS = (int, float, np.integer, np.floating, np.bool_)
_DATES = (pd.Timestamp, pd.Timedelta)

SortedLabels = tuple[FloatArray, set[object]]


def own_codes(values: Iterable[object]) -> dict[object, float] | None:
    """Code a column of numbers as itself; None if a value is not a number."""
    codes: dict[object, float] = {}
    for value in values:
        if not isinstance(value, _NUMBERS):
            return None
        codes[value] = float(value)
    return codes


def _code_mapping(enc: FittedEncoder) -> dict[object, float]:
    """Return the fitted category-to-code mapping.

    Args:
        enc (FittedEncoder): Encoder fitted on a single column.

    Returns:
        dict: Mapping from fitted category to its integer code as a float.

    Note:
        Values are plain Python floats, not the model's ``data_type``. The
        mapping is memoised per encoder and the output precision is a property
        of the call, so keeping it dtype-agnostic lets one encoder serve any
        requested precision; the conversion happens when the codes array is
        built.

    """
    mapping = getattr(enc, _MAPPING_ATTR, None)
    if mapping is None:
        mapping = own_codes(enc.categories_[0]) or {
            category: float(code) for code, category in enumerate(enc.categories_[0])
        }
        setattr(enc, _LABELS_ATTR, sorted_labels(mapping))
        setattr(enc, _MAPPING_ATTR, mapping)
    return mapping


def sorted_labels(codes: dict[object, float]) -> SortedLabels | None:
    """Give number labels in order, and the floats of 2**53 or more among them."""
    numbers = own_codes(codes)
    if numbers is None:
        return None
    ends = [np.inf, np.inf]
    labels = np.concatenate((np.negative(ends), np.sort([*numbers.values()]), ends))
    return labels, {v for v in codes if isinstance(v, float) and abs(v) >= 2**53}


def _find_code(
    value: Any,
    codes: dict[object, float],
    kinds: Container[type] = (),
) -> float:
    """Look a label up, also a date by its nanoseconds and the other way round."""
    if isinstance(value, np.integer) and not isinstance(value, np.timedelta64):
        value = int(value)
    if isinstance(value, (int, *_DATES)) and value not in codes:
        with suppress(ValueError, OverflowError):  # too far for nanoseconds
            if isinstance(value, _DATES) and getattr(value, "tz", None) is None:
                # Finer units keep their NumPy labels even for whole nanoseconds.
                native = value.asm8
                if (
                    isinstance(next(iter(codes), None), type(native))
                    and native in codes
                ):
                    return codes[native]
                value = value.value or np.nan  # 0 is an ordinary number
            elif type(value) is int and value:
                dates = (t(value) for t in _DATES if t in kinds)
                value = next((d for d in dates if d in codes), value)
    return codes.get(value, np.nan)


def find_codes(
    values: AnyArray,
    codes: dict[object, float],
    labels: SortedLabels | None,
    data_type: FloatDType,
) -> FloatArray:
    """Give the code of each value, or NaN if it is not a label."""
    if values.dtype.kind in "mM":  # the labels may be pandas or NumPy dates
        where, dates = pd.factorize(values)
        pairs = zip(pd.Series(dates).astype(object), dates, strict=True)
        known = [codes[b] if b in codes else _find_code(a, codes) for a, b in pairs]
        return np.array(known, dtype=data_type)[where]
    found = np.fromiter(
        map(codes.get, values.tolist(), repeat(np.nan)),
        dtype=data_type,
        count=len(values),
    )
    left = np.flatnonzero(np.isnan(found))
    cells: AnyArray = values[left]
    if left.size and labels is None and cells.dtype.kind in "iu":
        cells = cells.astype(object)  # integer nanoseconds from a pandas column
    if left.size and cells.dtype == object:
        cells = as_labels(cells, lookup=True)
        # which kinds of dates to try, told from the labels only if they are few
        kinds = {*map(type, codes)} if len(codes) <= len(cells) else _DATES
        found[left] = [_find_code(v, codes, kinds) for v in cells]
        lost = np.isnan(found[left])
        left, cells = left[lost], cells[lost]
    if not left.size or labels is None:
        return found

    ordered, long_floats = labels
    where = np.arange(left.size)
    floats: dict[type[Any], Any] = {}
    if cells.dtype.kind == "f":
        cells, where = np.unique(cells, return_inverse=True)
        floats[cells.dtype.type] = np.arange(len(cells))
    more = np.full(len(cells), np.nan, dtype=data_type)
    plain = cells.dtype.kind in "biu" and not long_floats
    for i, v in () if floats or plain else enumerate(cells):
        if isinstance(v, (float, np.floating)):
            floats.setdefault(type(v), []).append(i)
        elif long_floats and isinstance(v, (int, np.integer)) and abs(int(v)) < 2**1023:
            more[i] = float(v) if float(v) in long_floats else np.nan

    for own, at in floats.items():
        cell = cells[at].astype(float)[:, np.newaxis]
        around = ordered[np.searchsorted(ordered, cell) + np.arange(-2, 2)]
        for kind, whole in ((data_type, False), (own, issubclass(own, float))):
            with np.errstate(over="ignore", under="ignore"):
                near = around.astype(kind) == cell
                if kind is not own:  # 0.10000000149011612 stands for 0.1, 0.5 does not
                    hit = near.any(axis=1)
                    digits = f"%.{np.finfo(kind).precision + 4}g"
                    near[hit] &= cell[hit] != np.char.mod(digits, cell[hit]).astype(
                        float,
                    )
                if not whole:
                    near &= cell != np.floor(cell)
                near &= near.sum(axis=1, keepdims=True) == 1
                more[np.array(at)[near.any(axis=1)]] = around[near]
    found[left] = more[where]
    return found


def encode_categories(
    values: AnyArray,
    enc: FittedEncoder,
    data_type: FloatDType,
    col_idx: int,
) -> FloatArray:
    """Encode already-non-missing values.

    Args:
        values (AnyArray): 1-D array of raw values, guaranteed free of
            missing entries by the caller.
        enc (FittedEncoder): Encoder fitted on this column.
        data_type (FloatDType): Output precision.
        col_idx (int): Column index, named in the error message.

    Returns:
        FloatArray: 1-D codes, with ``np.nan`` where a value was not fitted.

    Raises:
        ValueError: If the encoder was fitted with ``handle_unknown="error"``
            and an unfitted value is present.

    """
    mapping = _code_mapping(enc)
    labels = getattr(enc, _LABELS_ATTR, None)
    codes = find_codes(values, mapping, labels, data_type)

    if enc.handle_unknown == "error":
        unknown = np.isnan(codes)
        if unknown.any():
            found = [*dict.fromkeys(values[unknown])]
            msg = (
                f"Found unknown categories {found} in column {col_idx} during transform"
            )
            raise ValueError(msg)

    return codes


def fitted_codes(model: "Gower") -> dict[int, dict[object, float]]:
    """Give the code of each fitted value of every nominal and binary feature."""
    binary = {**model.binary_symmetric_metadata, **model.binary_asymmetric_metadata}
    return {
        **{j: _code_mapping(e) for j, e in model.nominal_metadata.items()},
        **{j: own_codes(b["mapping"]) or b["mapping"] for j, b in binary.items()},
    }
