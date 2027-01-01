# Copyright (c) 2027 the gower-metric developers
# SPDX-License-Identifier: MIT

from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd

import gower_metric  # noqa: TC001  # Resolve Gower after the package finishes importing.
from gower_metric._typing import ObjectArray
from gower_metric.core.exceptions import PrecisionLossError, _warn_user
from gower_metric.utils.ranges import varies_before_rounding
from gower_metric.utils.to_array import is_sequence
from gower_metric.utils.transforms.encoding import _code_mapping, fitted_codes


def check_precision(
    model: "gower_metric.Gower",
    col_names: Sequence[object] | None,
    arr: ObjectArray,
) -> None:
    """Refuse fitted codes or ranges that ``model.data_type`` cannot hold."""
    precision = np.dtype(model.data_type).name
    wider = " Use a wider data_type." if precision != "float64" else ""
    ordinal = {j: _code_mapping(e) for j, e in model.ordinal_metadata.items()}
    for j, codes in {**fitted_codes(model), **ordinal}.items():
        if j in model.excluded_features:  # dropped, so its codes are never read
            continue
        stored: dict[float, object] = {}
        for value, code in codes.items():
            with np.errstate(over="ignore", under="ignore"):
                rounded = float(model.data_type(code))
            if np.isinf(rounded) and value not in (np.inf, -np.inf):
                name = col_names[j] if col_names is not None else j
                msg = f"Column {name!r} has a finite label whose code overflows {precision}."
                if wider and np.isfinite(code):
                    msg += " Use a wider data_type to avoid overflow."
                raise ValueError(msg)
            clash = stored.setdefault(rounded, value)
            if clash is not value:
                name = col_names[j] if col_names is not None else j
                msg = (
                    f"Column {name!r} ({model.feature_types[j]}) has labels {clash} "
                    f"and {value}, whose codes {precision} stores as the same number."
                    f"{wider if codes[clash] != code else ''}"
                )
                raise ValueError(msg)

    limit = float(np.finfo(model.data_type).max)
    for j, lo, hi, scale in (
        *zip(
            model.numeric_indices,
            model.numeric_mins,
            model.numeric_maxs,
            model.numeric_ranges,
            strict=True,
        ),
        *zip(
            model.ratio_scale_indices,
            model.ratio_mins,
            model.ratio_maxs,
            model.ratio_ranges,
            strict=True,
        ),
    ):
        constant = np.isfinite(lo) and lo == hi
        # An exact integer span can overflow even when the rounded endpoints fit.
        span = np.inf if np.isinf(scale) else float(hi) - float(lo)
        if not constant and max(abs(float(lo)), abs(float(hi)), span) > limit:
            name = col_names[j] if col_names is not None else j
            if not np.isfinite(lo) or not np.isfinite(hi):
                advice = "Use finite values."
            elif not np.isfinite(span):
                advice = "Rescale the values before fitting."
            else:
                advice = "Use a wider data_type."
            msg = (
                f"Column {name!r} spans {float(lo)} to {float(hi)}, which {precision} "
                f"cannot hold: its largest number is {limit}. {advice}"
            )
            raise ValueError(msg)
        with np.errstate(under="ignore"):
            lost = constant or model.data_type(lo) == model.data_type(hi)
            if lost and varies_before_rounding(arr[:, j]):
                name = col_names[j] if col_names is not None else j
                msg = (
                    f"Column {name!r}: {precision} rounds all values to one number. "
                    "Subtract a common offset before conversion."
                )
                raise PrecisionLossError(msg)
            if constant:
                continue
            top = model.data_type(max(abs(float(lo)), abs(float(hi))))
            step = float(top - np.nextafter(top, model.data_type(0)))
        if lost or (float(scale) > 0 and step > 0.01 * float(scale)):
            name = col_names[j] if col_names is not None else j
            loss = (
                "as one number, so they all count as equal"
                if lost
                else f"in steps of {step:g} against a scale of {float(scale):g}"
            )
            msg = f"Column {name!r}: {precision} stores its values {loss}.{wider}"
            _warn_user(msg)


class _NaT:
    """Represent pd.NaT in a pickle without a pandas version-specific loader."""


def _comparable(name: Any, distinguish: bool) -> Any:
    """Compare missing labels of the same kind even when NaN != NaN."""
    if isinstance(name, (str, int)):
        return name
    if isinstance(name, tuple):
        return tuple(_comparable(part, distinguish) for part in name)
    if pd.isna(name):
        if not distinguish:
            return None
        return (_NaT, float if isinstance(name, np.floating) else type(name))
    return plain_name(name)


def plain_name(name: Any) -> Any:
    """Return a column name in a form that every pandas can read from a pickle."""
    if isinstance(name, tuple):
        return tuple(map(plain_name, name))
    if isinstance(name, datetime) and name.tzinfo is not None:
        return name.astimezone(UTC)
    return _NaT if name is pd.NaT else name


def restore_name(name: Any) -> Any:
    """Restore a missing timestamp in a column name."""
    if isinstance(name, tuple):
        return tuple(map(restore_name, name))
    return pd.NaT if name is _NaT else name


def check_column_order(model: "gower_metric.Gower", *tables: object) -> None:
    """Refuse a table or record with the columns of ``fit`` in another order."""
    cache = model._row_cache  # noqa: SLF001
    for table in tables:
        fitted = model.fitted_columns
        if fitted is None:
            return
        if is_sequence(table) and any(
            issubclass(t, pd.Series) for t in {*map(type, table)}
        ):
            for row in table:
                if isinstance(row, pd.Series):
                    check_column_order(model, row)
        if not isinstance(table, (pd.DataFrame, pd.Series)):
            continue
        columns = table.axes[-1]
        if (
            columns.is_(fitted)
            or cache.passed.get(id(columns)) is columns
            or any(map(columns.is_, cache.columns))  # a row of a table has a view
        ):
            continue
        missing = any(
            not isinstance(axis, pd.MultiIndex) and axis.hasnans
            for axis in (columns, fitted)
        )
        if (
            columns.dtype != fitted.dtype
            or missing
            or columns.inferred_type == "mixed"
            or not columns.equals(fitted)
        ):
            current, original = columns.tolist(), fitted.tolist()
            special = missing or any(isinstance(n, tuple) for n in original)
            if special or not set(current).isdisjoint(original):
                # Older pickles stored NaT as NaN. Detect those permutations too.
                for distinguish in (True, False) if special else (True,):
                    names = [_comparable(n, distinguish) for n in current]
                    known = [_comparable(n, distinguish) for n in original]
                    if names == known:
                        break
                    if Counter(names) == Counter(known):
                        msg = (
                            "The columns are not in the order they had in fit. "
                            "Reorder them by position."
                        )
                        raise ValueError(msg)
        cache.columns = (columns, *cache.columns[:7])
        cache.passed[id(columns)] = columns


def constant_features(model: "gower_metric.Gower") -> list[int]:
    """Return the indices of features that do not vary in the fitted data."""
    out: list[int] = []
    for indices, mins, maxs in (
        (model.numeric_indices, model.numeric_mins, model.numeric_maxs),
        (model.ratio_scale_indices, model.ratio_mins, model.ratio_maxs),
    ):
        out.extend(j for pos, j in enumerate(indices) if not maxs[pos] > mins[pos])
    for j in model.categorical_ordinal_indices:
        counts = np.asarray(model.cat_ord_metadata[j]["counts"])
        if np.count_nonzero(counts > 0) < 2:  # noqa: PLR2004
            out.append(int(j))
    return sorted(out)


def empty_features(model: "gower_metric.Gower", arr: ObjectArray) -> list[int]:
    """Return the indices of features with no observed value in the fitted data."""
    nominal = model.categorical_nominal_indices
    out = [j for j in nominal if j not in model.nominal_metadata]
    for indices, mins in (
        (model.numeric_indices, model.numeric_mins),
        (model.ratio_scale_indices, model.ratio_mins),
    ):
        out.extend(j for pos, j in enumerate(indices) if np.isnan(mins[pos]))
    out.extend(
        j
        for j in model.categorical_ordinal_indices
        if not model.cat_ord_metadata[j]["counts"].any()
    )
    scanned = [*model.binary_symmetric_indices, *model.binary_asymmetric_indices]
    out.extend(j for j in scanned if pd.isna(arr[:, j]).all())
    return sorted(out)


def report_constant_features(
    model: "gower_metric.Gower",
    col_names: Sequence[object] | None,
    empty: Sequence[int],
) -> None:
    """Warn about excluded features and reject an empty model or conditional step."""
    stored = model.weights.astype(model.data_type)
    ordinal = (
        " Only declared ordinal levels count as observed."
        if not model.cat_ord_metadata.keys().isdisjoint(model.excluded_features)
        else ""
    )
    one = [*model.binary_symmetric_indices, *model.binary_asymmetric_indices]
    two = [*model.numeric_indices, *model.ratio_scale_indices]
    for step, cols in (
        ("one", one + model.categorical_nominal_indices),
        ("two", two + model.categorical_ordinal_indices),
    ):
        kept = [j for j in cols if j not in model.excluded_features]
        if model.conditional_distances and not stored[kept].any():
            msg = (
                f"step {step} of conditional_distances has nothing to compare: "
                "each of its features is constant, has no observed value or "
                f"has weight 0 in {np.dtype(model.data_type).name}"
                + ("." + ordinal if ordinal and step == "two" else "")
            )
            raise ValueError(msg)
    if not model.excluded_features:
        return
    names = [
        repr(col_names[j]) if col_names is not None else str(j)
        for j in model.excluded_features
    ]
    if len(model.excluded_features) == len(model.feature_types):
        msg = (
            "Every declared feature is constant or has no observed value in "
            "the fitted data, so there is nothing to compare: "
            + ", ".join(names)
            + ("." + ordinal if ordinal else "")
        )
        raise ValueError(msg)
    named = list(zip(model.excluded_features, names, strict=True))
    if empty:
        msg = (
            "Excluded from the coefficient because they have no observed "
            "value in the fitted data: "
            + ", ".join(name for j, name in named if j in empty)
            + ". They are left out of every comparison, so the result is what "
            "you get without the column." + ordinal
        )
        _warn_user(msg)
    constant = [name for j, name in named if j not in empty]
    if not constant:
        return
    msg = (
        "Excluded from the coefficient because they are constant in the "
        "fitted data: " + ", ".join(constant) + ". Podani (1999, p. 335): "
        "'variables with constant values are not allowed', in agreement "
        "with Gower's formula, which divides by the range. Each is "
        "dropped from both the numerator and the denominator, so the "
        "result is what you get without the column." + ordinal
    )
    _warn_user(msg)
