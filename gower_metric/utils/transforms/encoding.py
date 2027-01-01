# Copyright (c) 2027 the gower-metric developers
# SPDX-License-Identifier: MIT

from collections.abc import Container, Iterable
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import Decimal
from fractions import Fraction
from itertools import repeat
from typing import Any, cast

import numpy as np
import pandas as pd

import gower_metric  # noqa: TC001  # Resolve Gower after the package finishes importing.
from gower_metric._typing import AnyArray, FittedEncoder, FloatArray, FloatDType
from gower_metric.core.config import DurationLabel
from gower_metric.utils.ranges import _unrounded
from gower_metric.utils.to_array import PER_NS, as_labels

_MAPPING_ATTR = "_gower_code_mapping"
_LABELS_ATTR = "_gower_sorted_labels"
_NUMBERS = (int, float, np.integer, np.floating, np.bool_)
_DATES = (pd.Timestamp, pd.Timedelta)
_SMALL_FLOATS: tuple[type[np.float16], type[np.float32]] = (np.float16, np.float32)

SortedLabels = tuple[FloatArray, set[object]]


@dataclass(frozen=True, order=True, slots=True)
class _TimeLabel:
    """Compare mixed resolutions without converting both counts to int64."""

    duration: bool
    nanoseconds: object
    value: object = field(compare=False)
    use_count: bool = field(default=False, compare=False)

    def __repr__(self) -> str:
        """Show the original value in diagnostics."""
        return repr(self.value)


def _exact_time(value: Any, *, use_count: bool = False) -> object:
    """Keep the difference between an instant and a duration of the same length."""
    if not isinstance(value, (date, timedelta, np.datetime64, np.timedelta64)):
        return value
    if isinstance(value, pd.Timestamp) and value.tz is not None:
        return value
    duration = isinstance(value, (timedelta, np.timedelta64))
    if isinstance(value, timedelta) and not isinstance(value, pd.Timedelta):
        # A Python timedelta may exceed the pandas range.
        ticks: object = value // timedelta(microseconds=1) * 1000
    else:
        ticks = _unrounded(value)
    return _TimeLabel(duration, ticks, value, use_count)


def fit_labels(values: AnyArray, order: list[object] | None = None) -> AnyArray:
    """Use one representation for a column and its declared order."""
    labels = as_labels(
        values,
        separate_durations=order is not None
        and any(isinstance(v, DurationLabel) for v in order),
    )
    if labels is values:
        return labels
    native = (np.datetime64, np.timedelta64)
    if not (order and isinstance(order[0], _TimeLabel)) and not any(
        isinstance(v, native) and np.datetime_data(v.dtype)[0] in PER_NS for v in labels
    ):
        return labels
    if not all(isinstance(v, (date, timedelta, *native)) for v in labels):
        return labels
    if any(isinstance(v, pd.Timestamp) and v.tz is not None for v in labels):
        return values
    # Keep tick codes for durations in one fine unit, even in a declared order.
    first = values[0]
    if isinstance(first, np.timedelta64) and all(
        isinstance(v, np.timedelta64) and v.dtype == first.dtype for v in values
    ):
        return np.fromiter(
            (_exact_time(v, use_count=True) for v in values),
            dtype=object,
        )
    return np.fromiter(map(_exact_time, labels), dtype=object)


def _number(value: Any) -> float:
    """Report overflow even for Python integers too large for float64."""
    try:
        return float(value)
    except OverflowError as error:
        msg = (
            "A label is too large for a finite float64 code. "
            "Even a wider data_type cannot recover it. Use smaller labels."
        )
        raise ValueError(msg) from error


def own_codes(values: Iterable[object]) -> dict[object, float] | None:
    """Code a column of numbers as itself; None if a value is not a number."""
    codes: dict[object, float] = {}
    for value in values:
        if not isinstance(value, _NUMBERS) or (
            isinstance(value, np.timedelta64) and not isinstance(value.item(), int)
        ):
            return None
        codes[value] = _number(value)
    return codes


class _DurationCodes(dict[object, float]):
    """A mapping that needs duration labels separated from numbers on lookup."""


def label_codes(values: Iterable[object], dtype: FloatDType) -> dict[object, float]:
    """Reserve numeric labels first, keeping the declared order of binary states."""
    keys = list(values)
    times = (DurationLabel, _TimeLabel)
    if keys and isinstance(first := keys[0], times) and first.use_count:
        return {k: _number(k.value) for k in keys if isinstance(k, times)}
    numbers = own_codes(keys)
    if numbers is not None:
        return numbers
    result: dict[object, float] = (
        _DurationCodes() if any(isinstance(k, DurationLabel) for k in keys) else {}
    )
    exact = any(isinstance(v, (Decimal, Fraction)) for v in keys)
    used: set[float] = set()
    pending = []
    with np.errstate(over="ignore", under="ignore"):
        for i, key in enumerate(keys):
            result[key] = float(i)
            if not isinstance(key, (*_NUMBERS, Decimal, Fraction)) or isinstance(
                key,
                np.timedelta64,
            ):
                pending.append(key)
                continue
            if exact:
                # Keep colliding decimals and integers as distinct labels.
                with suppress(OverflowError):
                    number = _number(key) if isinstance(key, int) else float(key)
                    stored = float(dtype(number))
                    value = int(key) if isinstance(key, np.integer) else key
                    if np.isfinite(stored) and value == stored:
                        result[key] = stored
                        used.add(stored)
                        continue
                pending.append(key)
            else:
                result[key] = _number(key)
                used.add(float(dtype(result[key])))
    free = (float(i) for i in range(len(keys)) if i not in used)
    for key in pending:
        if result[key] in used:
            result[key] = next(free)
        used.add(result[key])
    return result


def _code_mapping(enc: FittedEncoder) -> dict[object, float]:
    """Return the fitted category-to-code mapping.

    Args:
        enc (FittedEncoder): Encoder fitted on a single column.

    Returns:
        dict: Mapping from fitted category to its numeric code.

    """
    mapping = getattr(enc, _MAPPING_ATTR, None)
    if mapping is None:
        mapping = label_codes(enc.categories_[0], getattr(enc, "dtype", np.float64))
        setattr(enc, _LABELS_ATTR, sorted_labels(mapping))
        setattr(enc, _MAPPING_ATTR, mapping)
    return mapping


def sorted_labels(codes: dict[object, float]) -> SortedLabels | None:
    """Give number labels in order, and the floats of 2**53 or more among them."""
    numbers = []
    long_floats: set[object] = set()
    for key, code in codes.items():
        if isinstance(key, (Decimal, Fraction, str, bytes)):
            continue
        if not isinstance(key, _NUMBERS) or isinstance(key, np.timedelta64):
            return None
        if code == float(key):
            numbers.append(code)
            if isinstance(key, float) and abs(key) >= 2**53:
                long_floats.add(key)
    if not numbers:
        return None
    ends = [np.inf, np.inf]
    labels = np.concatenate((np.negative(ends), np.sort(numbers), ends))
    return labels, long_floats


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
                if isinstance(next(iter(codes), None), _TimeLabel):
                    for duration in (False, True):
                        key = _TimeLabel(duration, value, value)
                        if key in codes:
                            return codes[key]
                    return np.nan
                dates = (t(value) for t in _DATES if t in kinds)
                value = next((d for d in dates if d in codes), value)
    return codes.get(value, np.nan)


def _lookup_labels(
    values: AnyArray,
    codes: dict[object, float],
    labels: SortedLabels | None,
) -> AnyArray:
    """Keep durations separate from numbers before the first dictionary lookup."""
    if labels is not None and values.dtype.kind in "Om":
        return as_labels(
            values,
            (timedelta, np.timedelta64),
            lookup=True,
            separate_durations=True,
        )
    if isinstance(codes, _DurationCodes):
        return as_labels(values, lookup=True, separate_durations=True)
    if isinstance(next(iter(codes), None), _TimeLabel):
        return np.fromiter(
            map(_exact_time, as_labels(values, lookup=True)),
            dtype=object,
        )
    return values


def find_codes(
    values: AnyArray,
    codes: dict[object, float],
    labels: SortedLabels | None,
    data_type: FloatDType,
) -> FloatArray:
    """Give the code of each value, or NaN if it is not a label."""
    values = _lookup_labels(values, codes, labels)
    if values.dtype.kind in "mM":  # the labels may be pandas or NumPy dates
        where, dates = pd.factorize(values)
        pairs = zip(pd.Series(dates).astype(object), dates, strict=True)
        known = [codes[b] if b in codes else _find_code(a, codes) for a, b in pairs]
        return np.array(known, dtype=data_type)[where]
    try:
        found = np.fromiter(
            map(codes.get, values.tolist(), repeat(np.nan)),
            dtype=data_type,
            count=len(values),
        )
        left = np.flatnonzero(np.isnan(found))
    except (TypeError, ValueError, OverflowError):  # unhashable or incomparable
        found = np.full(len(values), np.nan, dtype=data_type)
        ask = []
        for i, value in enumerate(values):
            try:
                found[i] = _find_code(value, codes)
            except (TypeError, ValueError, OverflowError):
                if not isinstance(value, (np.datetime64, np.timedelta64)):
                    continue
            if np.isnan(found[i]):
                ask.append(i)
        left = np.asarray(ask, dtype=np.intp)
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


def restore_fractions(
    model: "gower_metric.Gower",
    j: int,
    values: AnyArray,
) -> FloatArray | None:
    """Look up numeric labels at their input precision, leaving text codes alone."""
    if j in model.nominal_metadata:
        enc = model.nominal_metadata[j]
        codes = _code_mapping(enc)
        labels = getattr(enc, _LABELS_ATTR, None)
    else:
        binary = model.binary_symmetric_metadata.get(j)
        if binary is None:
            binary = model.binary_asymmetric_metadata[j]
        codes = own_codes(binary["mapping"]) or binary["mapping"]
        labels = sorted_labels(codes)
    if labels is None:
        return None
    if values.dtype == object:
        size = np.dtype(model.data_type).itemsize
        fractional = np.array(
            [
                isinstance(v, _SMALL_FLOATS)
                and v.itemsize < size
                and np.isfinite(v)
                and not v.is_integer()
                for v in values
            ],
            dtype=bool,
        )
    else:
        values = cast("FloatArray", values)
        fractional = np.isfinite(values) & (values != np.trunc(values))
    if not fractional.any():
        return None
    result = np.full(values.shape, np.nan, dtype=model.data_type)
    result[fractional] = find_codes(values[fractional], codes, labels, model.data_type)
    return result


def label_repr(value: object) -> str:
    """Keep the unseen-value policy even for huge integers or dates."""
    try:
        return repr(value)
    except (TypeError, ValueError, OverflowError):
        return f"<{type(value).__name__}>"


def label_list(values: Iterable[object], *, sort: bool = False) -> str:
    """List labels in a diagnostic, including unhashable cells."""
    try:
        return repr(sorted(values, key=str) if sort else [*dict.fromkeys(values)])
    except (TypeError, ValueError, OverflowError):
        return f"[{', '.join(map(label_repr, values))}]"


def ordinal_hint(
    values: Iterable[object],
    kind: str,
    enc: FittedEncoder | None = None,
) -> str:
    """Distinguish raw ordinal labels from codes that lost precision."""
    if kind == "encoded ordinal" and enc is not None:
        return f" (expected an integer code from 0 to {len(enc.categories_[0]) - 1})"
    if kind == "ordinal" and any(not isinstance(v, str) for v in values):
        return " (check the types of raw labels, since 1 and '1' differ)"
    return ""


def encode_categories(
    values: AnyArray,
    enc: FittedEncoder,
    data_type: FloatDType,
    col_idx: int,
    kind: str = "nominal",
) -> FloatArray:
    """Encode already-non-missing values.

    Args:
        values (AnyArray): 1-D array of raw values, guaranteed free of
            missing entries by the caller.
        enc (FittedEncoder): Encoder fitted on this column.
        data_type (FloatDType): Output precision.
        col_idx (int): Column index, named in the error message.
        kind (str): Nominal, ordinal or encoded ordinal, for the error message.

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
            unseen = values[unknown]
            msg = (
                f"Found unknown categories {label_list(unseen)} in column {col_idx} "
                f"during transform{ordinal_hint(unseen, kind, enc)}"
            )
            raise ValueError(msg)

    return codes


def fitted_codes(model: "gower_metric.Gower") -> dict[int, dict[object, float]]:
    """Give the code of each fitted value of every nominal and binary feature."""
    binary = {**model.binary_symmetric_metadata, **model.binary_asymmetric_metadata}
    return {
        **{j: _code_mapping(e) for j, e in model.nominal_metadata.items()},
        **{j: own_codes(b["mapping"]) or b["mapping"] for j, b in binary.items()},
    }
