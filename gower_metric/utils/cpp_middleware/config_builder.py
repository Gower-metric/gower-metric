# Copyright (c) 2027 the gower-metric developers
# SPDX-License-Identifier: MIT

import os
import threading
from inspect import getattr_static
from typing import TYPE_CHECKING, cast

import numpy as np
import pandas as pd

import gower_metric
from gower_metric.core.exceptions import IllegalStateError
from gower_metric.cpp import (
    HAS_FLOAT16,
    CppConfig,
    CppConfigData,
    CppConfigDataF,
    CppConfigDataH,
    CppConfigF,
    CppConfigH,
    _ConfigClasses,
    _CppConfig,
)
from gower_metric.utils.ranges import bounds_in_precision
from gower_metric.utils.transforms.encoding import (
    _code_mapping,
    _TimeLabel,
    fitted_codes,
    own_codes,
)

if TYPE_CHECKING:
    from typing import Protocol

    from gower_metric._typing import FloatArray

    class _ConfigArrays(Protocol):
        """Arrays with the precision selected by CLASSES_BY_ITEMSIZE."""

        ranges: FloatArray
        lower: FloatArray
        upper: FloatArray


CLASSES_BY_ITEMSIZE: dict[int, _ConfigClasses] = {
    np.dtype(np.float32).itemsize: (CppConfigF, CppConfigDataF),
    np.dtype(np.float64).itemsize: (CppConfig, CppConfigData),
}
if CppConfigH is not None and CppConfigDataH is not None:
    CLASSES_BY_ITEMSIZE[np.dtype(np.float16).itemsize] = (
        CppConfigH,
        CppConfigDataH,
    )

_NO_FLOAT16 = (
    "data_type=numpy.float16 needs a C++ compiler with _Float16, which this "
    "build of gower-metric does not have (MSVC, most likely). Use "
    "numpy.float32 or numpy.float64 instead. See the compatibility matrix in "
    "the README."
)


_publishing = threading.RLock()


def _renew_lock() -> None:
    """Replace the lock in the child after a fork."""
    global _publishing  # noqa: PLW0603
    _publishing = threading.RLock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_renew_lock)


def publish(
    model: "gower_metric.Gower",
    fitted: "gower_metric.Gower | None",
    *,
    only_if_unfitted: bool = False,
) -> None:
    """Replace the fit without queuing an old __dict__ on free-threaded Python."""
    state = (
        vars(fitted)
        if fitted is not None
        else {"_is_fitted": False, "_fitted_settings": {}}
    )
    with _publishing:
        if only_if_unfitted and vars(model)["_is_fitted"]:
            return
        old = vars(model).copy()  # run callbacks only after every field is in place
        vars(model).update(state)
    del old


def unshared(model: "gower_metric.Gower") -> "gower_metric.Gower":
    """Return a model to fit, which a ``fit`` in another thread does not reach."""
    if "fit" in vars(model) or "_is_fitted" not in vars(model):
        return model
    if type(model) is not gower_metric.Gower and (
        type(model).__getattribute__ is not object.__getattribute__
        or getattr_static(model, "fit", None) is not gower_metric.Gower.fit
        or getattr_static(model, "is_fitted", None) is not gower_metric.Gower.is_fitted
        or getattr_static(model, "transform", None) is not gower_metric.Gower.transform
    ):
        return model  # an override may need the original instance
    view = object.__new__(type(model))
    vars(view).update(vars(model))
    return view


_NOT_FITTED = "Operation not allowed: model is not fitted"


def as_fitted(model: "gower_metric.Gower") -> "gower_metric.Gower":
    """Require a fitted model for an operation that cannot fit its input."""
    view = fitted_view(model)
    if view is None:
        raise IllegalStateError(_NOT_FITTED)
    return view


def fitted_view(model: "gower_metric.Gower") -> "gower_metric.Gower | None":
    """Check and use the same snapshot even if a concurrent fit fails."""
    view = object.__new__(type(model))
    vars(view).update(vars(model))
    if not view.is_fitted:
        if vars(view).get("_is_fitted", True):  # a subclass refused the copy
            raise IllegalStateError(_NOT_FITTED)
        return None
    if type(view).__base__ is object:
        vars(view).update(view._fitted_settings)  # noqa: SLF001
    else:  # a subclass can keep a setting behind a property
        vars(view)["_is_fitted"] = False
        for key, value in view._fitted_settings.items():  # noqa: SLF001
            if key != "cpp_config":
                object.__setattr__(view, key, value)
    if view.cpp_config is None:  # after unpickling
        object.__setattr__(view, "cpp_config", build_cpp_config(view))
    vars(view)["_is_fitted"] = True
    return view


def build_cpp_config(self: "gower_metric.Gower") -> _CppConfig:
    """Build the native config matching ``self.data_type``'s precision.

    Returns:
        CppConfig | CppConfigF | CppConfigH: The populated native config
        (float64 / float32 / float16 respectively).

    Raises:
        ValueError: If the feature types do not cover every column, or if
            ``data_type`` is a width the kernel lacks.
        NotImplementedError: If ``data_type`` is float16 on a build without
            ``_Float16``.

    """
    untyped = [i for i in range(self.n_feats) if i not in self.feature_types]
    if untyped:
        msg = (
            f"feature_types has no type for column(s) {untyped}; "
            "every column needs one."
        )
        raise ValueError(msg)

    itemsize = np.dtype(self.data_type).itemsize
    if itemsize == np.dtype(np.float16).itemsize and not HAS_FLOAT16:
        raise NotImplementedError(_NO_FLOAT16)
    if itemsize not in CLASSES_BY_ITEMSIZE:
        msg = (
            f"data_type=numpy.{self.data_type.__name__} is {itemsize * 8}-bit "
            "here, and the C++ kernel computes in float32 or float64 (float16 "
            "too where built with _Float16). Use numpy.float64; calculate_matrix "
            "can still return this type through its own data_type argument."
        )
        raise ValueError(msg)

    config_cls, data_cls = CLASSES_BY_ITEMSIZE[itemsize]

    ranges = np.zeros(self.n_feats, dtype=self.data_type)
    with np.errstate(under="ignore"):
        ranges[self.numeric_indices] = self.numeric_ranges
        ranges[self.ratio_scale_indices] = self.ratio_ranges

    bandwidths = np.zeros(self.n_feats)
    if self._h_numeric.size:
        bandwidths[self.numeric_indices] = self._h_numeric
    if self._h_ratio.size:
        bandwidths[self.ratio_scale_indices] = self._h_ratio

    lower = np.full(self.n_feats, -np.inf)
    upper = np.full(self.n_feats, np.inf)
    for indices, mins, maxs in (
        (self.numeric_indices, self.numeric_mins, self.numeric_maxs),
        (self.ratio_scale_indices, self.ratio_mins, self.ratio_maxs),
    ):
        low, high = bounds_in_precision(mins, maxs, self.data_type)
        lower[indices] = low
        upper[indices] = high

    # C++ never reads a removed column
    lower[self.excluded_features] = -np.inf
    upper[self.excluded_features] = np.inf

    data = data_cls()
    data.feature_types = [self.feature_types[i] for i in range(self.n_feats)]
    data.feature_weights = np.ascontiguousarray(self.weights, dtype=float)
    arrays = cast("_ConfigArrays", data)
    arrays.ranges = ranges
    data.bandwidths = bandwidths
    with np.errstate(under="ignore"):
        arrays.lower = lower.astype(self.data_type)
        arrays.upper = upper.astype(self.data_type)
    data.out_of_range = "clip" if self.skip_oor else self.out_of_range
    data.missing_strategy = self.missing_strategy
    data.categorical_ordinal_calculation_type = (
        self.categorical_ordinal_calculation_type
    )
    data.conditional_distances = self.conditional_distances
    if (original := getattr(self, "step_one_weights", None)) is not None:
        data.step_one_weights = original
    data.conditional_distances_threshold_coeff = min(
        self.conditional_distances_threshold_coeff,
        np.iinfo(np.intc).max,  # from p_cat on, all mean the same
    )
    data.handle_unseen_binary_asymmetric = self.handle_unseen_binary_asymmetric
    data.handle_unseen_binary_symmetric = self.handle_unseen_binary_symmetric
    data.handle_unseen_categorical_nominal = self.handle_unseen_categorical_nominal
    data.handle_unseen_categorical_ordinal = self.handle_unseen_categorical_ordinal
    data.ordinal_counts = {
        int(j): self.cat_ord_metadata[j]["counts"].tolist()
        for j in self.categorical_ordinal_indices
        if j not in self.excluded_features
    }
    data.excluded_features = [int(j) for j in self.excluded_features]
    kept = {
        j: c for j, c in fitted_codes(self).items() if j not in self.excluded_features
    }
    data.category_values = {j: [*c.values()] for j, c in kept.items()}

    ordinal = {j: _code_mapping(self.ordinal_metadata[j]) for j in data.ordinal_counts}
    _record_label_types(self, {**kept, **ordinal})

    cfg = config_cls()
    cfg.configure_arguments(data)  # type: ignore[arg-type]
    return cfg


def _record_label_types(
    model: "gower_metric.Gower",
    mappings: dict[int, dict[object, float]],
) -> None:
    """Record which labels could be mistaken for their numeric codes."""
    text_columns = []
    text_labels = {}
    time_code_counts = {}
    recoded = []
    integer_labels = []
    only_numbers = True
    narrow = np.float16 if model.data_type is np.float16 else np.float32
    for j, c in mappings.items():
        codes = np.array([*c.values()])
        if own_codes(c) is None:  # a label may be a number or a text like "1"
            only_numbers = False
            labels = pd.Series([*c], dtype=object)
            said = pd.to_numeric(labels, errors="coerce").to_numpy()
            texts = np.array([isinstance(label, (str, bytes)) for label in c])
            if np.isnan(said).all():
                text_columns.append(j)
                originals = (v.value if isinstance(v, _TimeLabel) else v for v in c)
                dates = {
                    v for v in originals if isinstance(v, (pd.Timestamp, pd.Timedelta))
                }
                if (
                    isinstance(first := next(iter(c), None), _TimeLabel)
                    and first.use_count
                ):
                    integer_labels.append(j)
                elif dates:
                    time_code_counts[j] = len(c)
                    if any(
                        pd.Timestamp(i) in dates or pd.Timedelta(i) in dates
                        for i in range(1, len(c))
                    ):
                        integer_labels.append(j)
            else:
                text_labels[j] = c
                if not texts.all() or np.isnan(said).any():
                    integer_labels.append(j)
            positions = np.arange(len(c))
            other = (said < positions) | (said > positions)
            other &= ~texts | np.isin(said, codes)  # a text that spells a code
        else:
            with np.errstate(over="ignore", under="ignore"):
                other = (codes != codes.astype(narrow)) | (abs(codes) >= 2**53)
        if other.any():
            recoded.append(j)
    # at once: another thread may already read them
    vars(model).update(
        text_columns=text_columns,
        text_labels=text_labels,
        time_code_counts=time_code_counts,
        recoded=recoded,
        integer_labels=integer_labels,
        only_numbers=only_numbers,
    )
