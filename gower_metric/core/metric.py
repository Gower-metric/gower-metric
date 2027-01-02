# Copyright (c) 2027 the gower-metric developers
# SPDX-License-Identifier: MIT

import sys
from collections import UserString
from collections.abc import Callable, Iterable, Mapping, Sequence
from threading import local
from typing import Any, Self, TypeGuard, cast, overload

import numpy as np
import pandas as pd
from numpy.ma import MaskedArray
from pandas.api.extensions import ExtensionArray

from gower_metric._typing import (
    _FLOAT32,
    AnyArray,
    ArrayOrRows,
    BinaryMetadata,
    DataFrameOrArray,
    FittedEncoder,
    FloatArray,
    FloatDType,
    NativeKernel,
    OrdinalMetadata,
    Record,
)
from gower_metric.core.config import (
    BinaryValueOrders,
    Config,
    OrdinalValueOrders,
    OutOfRangeStrategy,
)
from gower_metric.core.exceptions import IllegalStateError, _warn_user
from gower_metric.cpp import _CppConfig
from gower_metric.utils.binary_ut import fit_binary_features
from gower_metric.utils.cat_ord_ut import get_cardinalities_mapping
from gower_metric.utils.categorical_ut import (
    fit_nominal_features,
    fit_ordinal_features,
)
from gower_metric.utils.cpp_middleware.config_builder import (
    as_fitted,
    build_cpp_config,
    publish,
    unshared,
)
from gower_metric.utils.discretization_types import (
    knn,
    silverman,
)
from gower_metric.utils.fit_checks import (
    check_column_order,
    check_precision,
    constant_features,
    empty_features,
    plain_name,
    report_constant_features,
    restore_name,
)
from gower_metric.utils.matrix.distance import (
    SKIPPING_OOR,
    as_encoded,
    as_native,
    check_dense,
    temporary_skip_oor,
    transform_for_kernel,
)
from gower_metric.utils.ranges import (
    as_floats,
    enforce_oor_policy,
    get_numeric_bounds,
    get_numeric_ranges,
    numeric_values,
    unstorable,
)
from gower_metric.utils.row_cache import RowEncodeCache
from gower_metric.utils.to_array import TABLE_NDIM, as_array, column_values, is_same
from gower_metric.utils.transforms import (
    transform_binary_asymmetric,
    transform_binary_symmetric,
    transform_categorical_nominal,
    transform_categorical_ordinal,
)
from gower_metric.utils.transforms.encoding import label_list, ordinal_hint
from gower_metric.utils.weight_scaling import scale_model_weights
from gower_metric.weights.weights import get_weights

_KEYED_BY_COLUMN = {
    "feature_types": "",
    "categorical_ordinal_values_order": " specified for categorical ordinal values",
    "binary_asymmetric_value_order": " specified for binary asymmetric values",
    "binary_symmetric_value_order": " specified for binary symmetric values",
}
"""Settings whose keys are column names or positions, with their part in an error."""

_SCALAR_SETTINGS = {
    key: "skip_oor" if key == "skip_out_of_range_validation" else key
    for key in Config.model_fields
    if key not in _KEYED_BY_COLUMN and key != "feature_weights"
}

_PENDING = local()

_BLOCK = 1024
"""Rows whose numeric columns ``transform`` reads together."""


def _raw_table(X: DataFrameOrArray, *, fitting: bool = False) -> AnyArray:
    """Keep time units and the precision of fractional labels during lookup."""
    if (
        type(X) is np.ndarray
        and X.dtype.isnative
        and (
            X.dtype.str.endswith("[ns]")
            or (not fitting and X.dtype.type in (np.float16, np.float32))
        )
    ):
        return X
    return as_array(X, object, fitting=fitting)


def _check_record_sizes(expected: int, a: AnyArray, b: AnyArray) -> None:
    """Check both records before looking up columns in either of them."""
    allowed = ((expected,), (1, expected))
    if a.shape not in allowed or b.shape not in allowed:
        msg = (
            f"The model was fitted on {expected} column{'s' if expected != 1 else ''}, "
            f"expected a vector or a single row, got shapes {a.shape} and {b.shape}."
        )
        raise ValueError(msg)


def _is_order(value: object) -> TypeGuard[Iterable[object]]:
    """Recognize ordered, reusable containers without consuming an iterator."""
    if isinstance(value, memoryview):
        try:
            next(iter(value), None)  # Some buffer formats cannot be read in Python.
        except (TypeError, ValueError, NotImplementedError):
            return False
    return (
        isinstance(value, (Sequence, np.ndarray, pd.Index, pd.Series, ExtensionArray))
        and not isinstance(value, (str, bytes, bytearray, UserString))
        and getattr(value, "ndim", 1) == 1
    )


def _same_order(a: object, b: object) -> bool:
    """Track a container by identity. Pickle can restore an inactive scalar twice."""
    return a is b or (
        type(a) is type(b)
        and pd.api.types.is_scalar(a)
        and pd.Series([a], dtype=object).equals(pd.Series([b], dtype=object))
    )


def _equal(a: Any, b: Any) -> bool:
    """Tell whether a column has the same type or order in two settings."""
    if isinstance(a, str) and isinstance(b, str):
        return a == b
    if not _is_order(a) or not _is_order(b):
        return _same_order(a, b)
    one, two = (pd.Series([*values], dtype=object) for values in (a, b))
    return one.equals(two)  # unlike ==, this takes NaN as equal to NaN


class _Orders(dict[object, object]):
    """Remember a clear even when all columns of this kind are absent."""

    cleared = False

    def clear(self) -> None:
        """Discard the orders of present and absent columns."""
        super().clear()
        self.cleared = True


class Gower:
    """Compute Gower distance for mixed data types."""

    def __init__(
        self,
        config: Config,
    ) -> None:
        """Initialize a model with a validated copy of the settings.

        Args:
            config (Config): Feature types and comparison settings.

        Raises:
            ValueError: If the settings no longer pass validation.

        Example:
            >>> from gower_metric import Config, Gower
            >>> cfg = Config(feature_types={0: "numeric", 1: "categorical_nominal"})
            >>> gower = Gower(cfg)
            >>> gower.is_fitted
            False

        """
        # A Config can change after validation. Validate and copy its fields again.
        fields = vars(config).copy()
        for key in fields.keys() - Config.model_fields.keys():
            if key in type(config).model_fields or key not in config.model_fields_set:
                del fields[key]
        config = Config.model_validate(fields)
        self.feature_types: dict[int | str, str] = dict(config.feature_types)

        self.feature_weights = config.feature_weights

        self.data_type: FloatDType = (
            config.data_type if config.data_type is not None else np.float32
        )

        self.numeric_indices: list[int] = []
        self.categorical_nominal_indices: list[int] = []
        self.categorical_ordinal_indices: list[int] = []
        self.binary_asymmetric_indices: list[int] = []
        self.binary_symmetric_indices: list[int] = []
        self.ratio_scale_indices: list[int] = []
        self.ratio_ranges: FloatArray = np.array([])
        self.numeric_ranges: FloatArray = np.array([])
        self.numeric_mins: FloatArray = np.array([])
        self.numeric_maxs: FloatArray = np.array([])
        self.ratio_mins: FloatArray = np.array([])
        self.ratio_maxs: FloatArray = np.array([])

        self.scale_method: str = config.scale_method

        self.missing_strategy: str = config.missing_strategy
        self.categorical_ordinal_values_order: OrdinalValueOrders | None = (
            config.categorical_ordinal_values_order
        )

        self.categorical_ordinal_calculation_type = (
            config.categorical_ordinal_calculation_type
        )

        self.discretization: str | None = config.discretization
        self.silverman_constant: int | float = config.silverman_constant

        self.k_neighbors: int | None = config.k_neighbors

        self.conditional_distances: bool = config.conditional_distances

        self.conditional_distances_threshold_coeff: int = (
            config.conditional_distances_threshold_coeff
        )

        self.handle_unseen_binary_asymmetric = config.handle_unseen_binary_asymmetric
        self.binary_asymmetric_value_order: BinaryValueOrders | None = (
            config.binary_asymmetric_value_order
        )

        self.handle_unseen_binary_symmetric = config.handle_unseen_binary_symmetric
        self.binary_symmetric_value_order: BinaryValueOrders | None = (
            config.binary_symmetric_value_order
        )

        self.handle_unseen_categorical_nominal = (
            config.handle_unseen_categorical_nominal
        )
        self.handle_unseen_categorical_ordinal = (
            config.handle_unseen_categorical_ordinal
        )

        self.out_of_range: OutOfRangeStrategy = config.out_of_range
        self.skip_oor: bool = config.skip_out_of_range_validation

        self._is_fitted: bool = False
        self._fitted_settings: dict[str, Any] = {}
        self._names: dict[tuple[str, object], object] = {}
        self._placed: dict[str, dict[object, object] | None] = {}
        self._row_cache = RowEncodeCache()
        self.binary_symmetric_metadata: dict[int, BinaryMetadata] = {}
        self.binary_asymmetric_metadata: dict[int, BinaryMetadata] = {}
        self.nominal_metadata: dict[int, FittedEncoder] = {}
        self.ordinal_metadata: dict[int, FittedEncoder] = {}
        self.excluded_features: list[int] = []
        self.text_columns: list[int] = []
        self.text_labels: dict[int, dict[object, float]] = {}
        self.time_code_counts: dict[int, int] = {}
        self.recoded: list[int] = []
        self.integer_labels: list[int] = []
        self.only_numbers: bool = False
        self.n_feats: int = 0
        self.fitted_columns: pd.Index[Any] | None = None
        self.weights: FloatArray = np.array([])
        self.step_one_weights: FloatArray | None = None

    @property
    def cpp_config(self) -> _CppConfig | None:
        """The native config belongs to the fit that created it."""
        return self._fitted_settings.get("cpp_config")

    @cpp_config.setter
    def cpp_config(self, value: _CppConfig | None) -> None:
        self._fitted_settings["cpp_config"] = value

    @property
    def is_fitted(self) -> bool:
        """Whether the Gower instance has been fitted.

        Returns:
            bool: True if the instance has been fitted and is ready for use.

        """
        return getattr(self, "_is_fitted", False)

    def __getstate__(self) -> dict[str, object]:
        """Return picklable state, dropping the native config handle.

        Returns:
            dict[str, object]: Instance state without the native config.

        """
        state = self.__dict__.copy()
        state["_fitted_settings"] = {**state["_fitted_settings"], "cpp_config": None}
        names = state["fitted_columns"]
        if names is not None:  # plain names, which every pandas can read
            plain = [*map(plain_name, names.tolist())]
            names = pd.Index(plain, dtype=object, tupleize_cols=False)
            state["fitted_columns"] = names
        return state

    def __setstate__(self, state: dict[str, object]) -> None:
        """Restore instance state, re-seeding the fields a pickle may predate.

        Args:
            state (dict[str, object]): State produced by ``__getstate__``.

        """
        self.__dict__.update(state)
        self.__dict__.pop("cpp_config", None)
        self.__dict__.setdefault("fitted_columns", None)
        if self.fitted_columns is not None:
            self.fitted_columns = pd.Index(
                [*map(restore_name, self.fitted_columns.tolist())],
                dtype=object,
                tupleize_cols=False,
            )
        self.__dict__.setdefault("_names", {})
        self.__dict__.setdefault("_placed", {})
        self.__dict__["_row_cache"] = (
            RowEncodeCache(self._row_cache.maxsize)
            if "_row_cache" in state
            else RowEncodeCache()
        )
        if "_fitted_settings" not in state:
            vars(self)["_fitted_settings"] = self._settings() if self.is_fitted else {}

    def _settings(self) -> dict[str, Any]:
        """Keep the settings that transform and the native kernel read after fit."""
        return {
            "cpp_config": None,
            "feature_types": dict(self.feature_types),
            "data_type": self.data_type,
            "missing_strategy": self.missing_strategy,
            "out_of_range": self.out_of_range,
            "skip_oor": self.skip_oor,
            "categorical_ordinal_calculation_type": self.categorical_ordinal_calculation_type,
            "conditional_distances": self.conditional_distances,
            "conditional_distances_threshold_coeff": self.conditional_distances_threshold_coeff,
            "handle_unseen_binary_asymmetric": self.handle_unseen_binary_asymmetric,
            "handle_unseen_binary_symmetric": self.handle_unseen_binary_symmetric,
            "handle_unseen_categorical_nominal": self.handle_unseen_categorical_nominal,
            "handle_unseen_categorical_ordinal": self.handle_unseen_categorical_ordinal,
        }

    def fit(self, X: DataFrameOrArray) -> Self:
        """Learn numeric bounds, scales and category codes from a table.

        Changes to model settings take effect on the next fit. Fit checks
        scalar settings and active ordinal orders against ``Config``. An
        edited order can also be a 1D NumPy array, pandas Index or Series.
        Each binary order must be a sequence of two labels.

        Args:
            X (DataFrameOrArray): Dense table of shape ``(n_samples, n_features)``.
                Use a DataFrame, a 2D array or a sequence of rows. A DataFrame
                lets you specify columns by name. Fit resolves names to positions.

        Returns:
            Gower: The fitted instance.

        Raises:
            ValueError: If the input is a SciPy sparse matrix, the table or settings
                are invalid, or the model cannot represent the ranges or codes.
                Fit also rejects a table if all declared features are excluded
                or a conditional step has no retained feature with positive weight.
            PrecisionLossError: If rounding collapses all distinct integers,
                dates, durations or ``Decimal`` values in a numeric column.
            TypeError: If a numeric column holds complex numbers or an
                incompatible mix of dates, durations and numbers.
            NotImplementedError: If the model requests ``np.float16`` on a build
                without native half precision.

        Warns:
            UserWarning: For excluded columns, loss of numeric precision or
                undeclared ordinal labels with the warning policy.

        Example:
            >>> import pandas as pd
            >>> from gower_metric import Config, Gower
            >>> data = pd.DataFrame({"age": [20, 40], "city": ["A", "B"]})
            >>> cfg = Config(feature_types={"age": "numeric", "city": "categorical_nominal"},
            ...              feature_weights={"age": 2.0})
            >>> gower = Gower(cfg).fit(data)
            >>> gower.is_fitted
            True

        """
        sparse = sys.modules.get("scipy.sparse")
        if sparse is not None and sparse.issparse(X):
            msg = "Sparse matrices are currently not supported as direct input. Please convert to dense."
            raise ValueError(msg)

        # Fit a copy so a running call can keep reading the previous fit.
        new = object.__new__(type(self))
        vars(new).update(self.__dict__, _is_fitted=False, _fitted_settings={})
        transforming = getattr(_PENDING, "model", None) is self
        try:
            if transforming:
                _PENDING.model = new
            Gower._fit(new, X)
        except BaseException:  # and no stale model
            publish(self, None)
            raise
        finally:
            if transforming:
                _PENDING.model = self
        publish(self, new)
        return self

    def _fit_for_transform(
        self,
        fit: Callable[[DataFrameOrArray], object],
        X: DataFrameOrArray,
    ) -> None:
        """Leave warnings about active ordinal columns to the upcoming transform."""
        previous = getattr(_PENDING, "model", None)
        try:
            _PENDING.model = self
            fit(X)
        finally:
            _PENDING.model = previous

    def _check_fit_settings(self) -> OrdinalValueOrders:
        """Validate edits after resolving column names, keeping inactive orders for later."""
        orders = self.categorical_ordinal_values_order or {}
        active = {}
        for j in self.categorical_ordinal_indices:
            if j not in orders:
                msg = "Categorical ordinal values order is missing"
                raise ValueError(msg)
            order = orders[j]
            if isinstance(order, np.ndarray | pd.Index | pd.Series) and order.ndim == 1:
                order = order.tolist()
            active[j] = order

        fields = {key: getattr(self, attr) for key, attr in _SCALAR_SETTINGS.items()}
        fields["feature_types"] = self.feature_types
        fields["categorical_ordinal_values_order"] = active
        config = Config.model_validate(fields)
        if config.data_type is None:
            config.data_type = np.float32
        for key, attr in _SCALAR_SETTINGS.items():
            value = getattr(config, key)
            if value is not fields[key]:
                setattr(self, attr, value)
        return config.categorical_ordinal_values_order or {}

    def _fit(self, X: DataFrameOrArray) -> None:  # noqa: C901, PLR0912, PLR0915
        """Do the work of ``fit`` on this instance itself."""
        # Check each binary pair before a name and a position can merge.
        for setting, purpose in _KEYED_BY_COLUMN.items():
            entries = getattr(self, setting)
            if not purpose or entries is None:
                continue
            if not isinstance(entries, Mapping):
                msg = f"{setting} must map columns to their levels."
                raise ValueError(msg)  # noqa: TRY004 - Match Config validation.
            if setting.startswith("binary_"):
                for column, pair in entries.items():
                    if not _is_order(pair):
                        msg = f"{setting}[{column!r}] must be an ordered pair."
                        raise ValueError(msg)
        previous, last, types = self._names, self._placed, self.feature_types
        before = getattr(self, "_before", last)
        kept = types is last.get("feature_types")
        if not all(isinstance(k, (int, str)) for k in types):
            self.feature_types = types = {**Config.check_feature_types(types)}
        col_names: Sequence[object] | None = None
        cols: list[object] | None = None
        if isinstance(X, pd.DataFrame):
            cols = col_names = list(X.columns)
        elif kept:  # an array has the names of the last table
            cols = [k for (setting, _), k in self._names.items() if not setting] or None
        # the orders whose column is gone, until it is back or the setting is new
        gone: dict[tuple[str, object], object] = {
            (s, k): order
            for (s, k), order in self._names.items()
            if isinstance(k, str)
            and getattr(self, s) is last.get(s)
            and not getattr(last[s], "cleared", False)
        }
        if cols is not None:
            names: dict[tuple[str, object], object] = {}
            positions: dict[object, int] = {}
            for i, label in enumerate(cols):
                names["", i] = str.__str__(label) if isinstance(label, str) else i
                if isinstance(label, str):
                    positions.setdefault(str.__str__(label), i)
            placed: dict[str, dict[object, object] | None] = {}
            old_types = before.get("feature_types") or {}
            if not kept:
                old_types = {
                    previous.get(("feature_types", j), j): v
                    for j, v in old_types.items()
                }
            changed = types != old_types
            after_array = ("", 0) not in previous
            for setting, purpose in _KEYED_BY_COLUMN.items():
                given = getattr(self, setting)
                left = before.get(setting) or {}
                kind = setting.partition("_value")[0]
                active = placed.get("feature_types") or {}
                waiting = False
                keyed: dict[object, object] = {}
                source: dict[object, object] = {}
                items = [*(given or {}).items()]
                follow: dict[int, str] = {}
                if purpose:  # in an order a name wins over a position, so it comes last
                    items.sort(key=lambda item: isinstance(item[0], str))
                    if given and previous:
                        for key, value in items:
                            if isinstance(key, str):
                                continue
                            saved = previous.get((setting, key))
                            if not changed and not after_array:
                                # An edit still refers to the same named column.
                                name = previous.get(("feature_types", key), saved)
                                if isinstance(saved, tuple):
                                    name = saved[0]
                                if isinstance(name, str):
                                    follow[key] = name
                                continue
                            if (
                                not isinstance(saved, tuple)
                                or not _same_order(saved[1], value)
                                or not _equal(left.get(key, ()), value)
                            ):
                                continue
                            # Positional types and their orders must stay together.
                            dest = positions.get(saved[0])
                            if (
                                not after_array
                                or key not in types
                                or types[key] != kind
                                or active.get(dest) == kind
                            ):
                                follow[key] = saved[0]
                    if given and follow:
                        # A new positional order pins its whole permutation chain.
                        target = {
                            positions[n]: j
                            for j, n in follow.items()
                            if n in positions and active.get(j) == kind
                        }
                        for start in given.keys() - follow.keys():
                            fixed = start
                            while fixed in target:
                                fixed = target.pop(fixed)
                                del follow[fixed]
                for key, value in items:
                    k = follow.get(key, key)
                    if kept and not purpose:
                        k = previous.get((setting, key), key)
                    if isinstance(k, str):
                        if k not in positions:
                            if purpose and k != key:
                                names[setting, k] = value
                                waiting = True
                                continue
                            msg = f"Column name '{k}'{purpose} not found in DataFrame."
                            raise ValueError(msg)
                        i = positions[k]
                    else:
                        i = cast("int", k)
                    if i in keyed and not _equal(keyed[i], value):
                        # what the last fit left gives way to what was set later
                        both = source[i], key
                        new = [
                            j not in left
                            or not _equal(left[j], given[j])
                            or (
                                purpose
                                and changed
                                and (setting, j) in previous
                                and j not in follow
                            )
                            for j in both
                        ]
                        if all(new):
                            msg = f"{setting} gives column {cols[i]!r} two values."
                            raise ValueError(msg)
                        if new[0] or (not new[1] and source[i] in follow):
                            continue
                    if isinstance(k, str):
                        names[setting, i] = (k, value) if purpose else k
                    elif purpose and changed and ("feature_types", i) in names:
                        names[setting, i] = (names["feature_types", i], value)
                    keyed[i], source[i] = value, key
                for (s, k), order in gone.items():
                    if s != setting:
                        continue
                    if k not in positions or active.get(positions[k]) != kind:
                        names[s, k] = order
                        waiting = True
                    elif positions[k] not in keyed:
                        keyed[positions[k]] = order
                        names[s, positions[k]] = (k, order)
                # an array that moves no key leaves the dict of the user in place
                moved = cols is col_names or [*keyed] != [*(given or ())]
                if waiting and moved:
                    keyed = _Orders(keyed)
                placed[setting] = keyed if (given or keyed) and moved else given
            self._names, self._placed = names, placed
            for setting, value in placed.items():
                setattr(self, setting, value)
        else:
            if any(isinstance(k, str) for k in types):
                msg = "Column names in feature_types require a DataFrame."
                raise ValueError(msg)
            for (s, pos), saved in self._names.items():
                if not isinstance(pos, int):
                    continue
                if isinstance(saved, tuple):
                    current = getattr(self, s) or {}
                    if (
                        pos in current
                        and _same_order(current[pos], saved[1])
                        and _equal((before.get(s) or {}).get(pos, ()), saved[1])
                    ):
                        gone[s, pos] = saved
                elif s and s != "feature_types" and isinstance(saved, str):
                    order = (last.get(s) or {}).get(pos)
                    if order is not None and (getattr(self, s) or {}).get(pos) is order:
                        gone[s, pos] = (saved, order)
                elif kept:
                    gone[s, pos] = saved
            self._names = gone
            self._placed = {s: getattr(self, s) for s in _KEYED_BY_COLUMN}

        for kind in ("binary_symmetric", "binary_asymmetric"):
            setting = f"{kind}_value_order"
            for j, order in (getattr(self, setting) or {}).items():
                if isinstance(j, str) or self.feature_types.get(j) == kind:
                    continue
                # A named order can move while the types stay at their positions.
                named = self._names.get((setting, j))
                if isinstance(named, tuple) and any(
                    s == setting
                    and isinstance(old, tuple)
                    and old[0] == named[0]
                    and old[1] is order
                    for (s, _), old in previous.items()
                ):
                    continue
                msg = f"{setting} contains non-{kind} column {j}"
                raise ValueError(msg)

        self.numeric_indices = [
            i
            for i, t in self.feature_types.items()
            if isinstance(i, int) and t == "numeric"
        ]
        self.categorical_nominal_indices = [
            i
            for i, t in self.feature_types.items()
            if isinstance(i, int) and t == "categorical_nominal"
        ]
        self.categorical_ordinal_indices = [
            i
            for i, t in self.feature_types.items()
            if isinstance(i, int) and t == "categorical_ordinal"
        ]
        self.binary_asymmetric_indices = [
            i
            for i, t in self.feature_types.items()
            if isinstance(i, int) and t == "binary_asymmetric"
        ]
        self.binary_symmetric_indices = [
            i
            for i, t in self.feature_types.items()
            if isinstance(i, int) and t == "binary_symmetric"
        ]
        self.ratio_scale_indices = [
            i
            for i, t in self.feature_types.items()
            if isinstance(i, int) and t == "ratio_scale_interval"
        ]
        arr = cast("Any", _raw_table(X, fitting=True))
        if arr.ndim != TABLE_NDIM:
            msg = f"X must be a two-dimensional table, got shape {arr.shape}."
            raise ValueError(msg)

        self.n_feats = arr.shape[1]
        self.fitted_columns = X.columns if isinstance(X, pd.DataFrame) else None
        if col_names is not None:
            col_names = [self._names["", j] for j in range(self.n_feats)]

        int_keys = [k for k in self.feature_types if isinstance(k, int)]
        outside = [k for k in int_keys if not 0 <= k < self.n_feats]
        if outside:
            msg = (
                f"feature_types references column index {max(outside)}, "
                f"but data has only {self.n_feats} columns."
            )
            raise ValueError(msg)

        orders = Gower._check_fit_settings(self)
        if self.ratio_scale_indices:
            self.ratio_ranges = get_numeric_ranges(
                arr,
                self.ratio_scale_indices,
                self.scale_method,
                self.data_type,
                col_names,
            )
            self.ratio_mins, self.ratio_maxs = get_numeric_bounds(
                arr,
                self.ratio_scale_indices,
                self.data_type,
            )
        else:
            self.ratio_ranges = np.array([])
            self.ratio_mins = np.array([])
            self.ratio_maxs = np.array([])

        if self.numeric_indices:
            self.numeric_ranges = get_numeric_ranges(
                arr,
                self.numeric_indices,
                self.scale_method,
                self.data_type,
                col_names,
            )
            self.numeric_mins, self.numeric_maxs = get_numeric_bounds(
                arr,
                self.numeric_indices,
                self.data_type,
            )
        else:
            self.numeric_ranges = np.array([])
            self.numeric_mins = np.array([])
            self.numeric_maxs = np.array([])

        if self.discretization == silverman.NAME:
            self._h_ratio = np.array(
                [
                    silverman.bandwidth(
                        as_floats(arr[:, j]),
                        c=self.silverman_constant,
                        dtype=self.data_type,
                    )
                    for j in self.ratio_scale_indices
                ],
                dtype=float,
            )
            self._h_numeric = np.array(
                [
                    silverman.bandwidth(
                        as_floats(arr[:, j]),
                        c=self.silverman_constant,
                        dtype=self.data_type,
                    )
                    for j in self.numeric_indices
                ],
                dtype=float,
            )
        elif self.discretization == knn.NAME:
            one = getattr(X, "dtype", None)
            dtypes = X.dtypes if isinstance(X, pd.DataFrame) else [one] * self.n_feats
            kinds = [getattr(t, "type", None) for t in dtypes]
            given = [t if t in (np.float16, np.float32) else np.float64 for t in kinds]
            self._h_ratio = np.array(
                [
                    knn.bandwidth(
                        as_floats(arr[:, j], given[j]),
                        k=self.k_neighbors,
                        dtype=self.data_type,
                    )
                    for j in self.ratio_scale_indices
                ],
                dtype=float,
            )
            self._h_numeric = np.array(
                [
                    knn.bandwidth(
                        as_floats(arr[:, j], given[j]),
                        k=self.k_neighbors,
                        dtype=self.data_type,
                    )
                    for j in self.numeric_indices
                ],
                dtype=float,
            )
        else:
            self._h_ratio = np.empty(0)
            self._h_numeric = np.empty(0)

        self.cat_ord_metadata: dict[int | str, OrdinalMetadata] = {}
        levels: dict[int | str, Sequence[str]] = {}
        for j in self.categorical_ordinal_indices:
            col = arr[:, j]
            counts_map = get_cardinalities_mapping(col)
            levels[j] = orders[j]
            declared = set(levels[j])
            if len(declared) < len(levels[j]):
                msg = f"In column {j}, the predefined categories contain duplicate elements."
                raise ValueError(msg)
            strategy = self.handle_unseen_categorical_ordinal
            if strategy != "missing" and (unseen := counts_map.keys() - declared):
                found = label_list(unseen, sort=True)
                hint = ordinal_hint(unseen, "ordinal")
                if strategy == "error":
                    msg = (
                        f"Found unknown categories {found} in column {j} "
                        f"during fit{hint}"
                    )
                    raise ValueError(msg)
                msg = (
                    f"Unseen values {found} in ordinal column {j} are not in its "
                    f"declared order{hint}. Treating as missing."
                )
                # A dropped column is never read again by transform.
                varies = len(counts_map) - len(unseen) > 1
                if not varies or getattr(_PENDING, "model", None) is not self:
                    _warn_user(msg)
            if self.categorical_ordinal_calculation_type == "kaufman":
                # each rank occurs at least once (Kaufman & Rousseeuw, 1990)
                levels[j] = [v for v in levels[j] if v in counts_map] or levels[j]
            counts_arr = np.asarray(
                [counts_map.get(v, 0) for v in levels[j]],
                dtype=float,
            )

            self.cat_ord_metadata[j] = {"counts": counts_arr}

        # on an array a text key is a name of the last table or else a position
        keys: Any = getattr(self.feature_weights, "keys", tuple)()
        known = {k for k in keys if isinstance(k, str)} <= {*map(str, cols or ())}
        self.weights = get_weights(
            n_features=self.n_feats,
            config=self.feature_weights,
            col_names=cols if known or col_names is not None else None,
        )

        self.binary_symmetric_metadata = fit_binary_features(
            arr,
            self.binary_symmetric_indices,
            binary_value_order=self.binary_symmetric_value_order,
            data_type=self.data_type,
        )

        # Only the keys in feature_types can be used to declare an order.
        order_keys = (
            [self._names.get(("feature_types", j), j) for j in range(self.n_feats)]
            if col_names is not None and self.binary_asymmetric_indices
            else None
        )
        self.binary_asymmetric_metadata = fit_binary_features(
            arr,
            self.binary_asymmetric_indices,
            binary_value_order=self.binary_asymmetric_value_order,
            data_type=self.data_type,
            asymmetric=True,
            col_names=order_keys,
        )

        self.nominal_metadata = fit_nominal_features(
            arr,
            self.categorical_nominal_indices,
            self.data_type,
            handle_unseen=self.handle_unseen_categorical_nominal,
        )

        self.ordinal_metadata = fit_ordinal_features(
            arr,
            self.categorical_ordinal_indices,
            levels,
            self.data_type,
            handle_unseen=self.handle_unseen_categorical_ordinal,
        )

        empty = empty_features(self, arr)
        self.excluded_features = sorted({*constant_features(self), *empty})
        check_precision(self, col_names, arr)
        # A shift into the subnormal range can merge adjacent weights.
        self.step_one_weights = self.weights if self.conditional_distances else None
        self.weights = scale_model_weights(self)
        report_constant_features(self, col_names, empty)

        self._fitted_settings = self._settings()
        # The public dictionaries and their lists can both change in place.
        self._before: dict[str, dict[object, object]] = {
            s: {
                j: tuple(order) if _is_order(order) else order
                for j, order in values.items()
            }
            for s, values in self._placed.items()
            if s != "feature_types" and values
        }
        self._before["feature_types"] = self._fitted_settings["feature_types"]
        self.cpp_config = build_cpp_config(self)
        self._row_cache = RowEncodeCache(self._row_cache.maxsize)

        self._is_fitted = True

    @overload
    def transform(self, X: ArrayOrRows) -> FloatArray: ...

    @overload
    def transform(self, X: pd.DataFrame) -> pd.DataFrame: ...

    def transform(self, X: DataFrameOrArray) -> pd.DataFrame | FloatArray:
        """Encode raw values in the fitted model's precision.

        Use the result as numeric input for later comparisons, including in
        scikit-learn. The fitted ranges and codes stay unchanged. Excluded
        columns contain zeros. Numeric dates and durations use nanoseconds,
        with dates measured from 1970-01-01.

        Args:
            X (DataFrameOrArray): Dense table of shape ``(n_samples, n_features)``
                with the same column order as in ``fit``. DataFrame columns are
                read by position. The model rejects a detected permutation of
                the fitted labels.

        Returns:
            pd.DataFrame | FloatArray: A table of the same shape. A DataFrame
            keeps its index and columns. Other inputs give a NumPy array.

        Raises:
            IllegalStateError: If the model has not been fitted.
            ValueError: For SciPy sparse input, invalid columns, infinity in active
                numeric or ratio columns, or values rejected by the configured
                policies.
            TypeError: If an active numeric column holds complex numbers or an
                incompatible mix of dates, durations and numbers.

        Warns:
            UserWarning: For unseen labels or out-of-range values when the
                corresponding policy is ``"warning"``.

        Example:
            >>> import pandas as pd
            >>> from gower_metric import Config, Gower
            >>> data = pd.DataFrame({"city": ["A", "B"]}, index=[10, 20])
            >>> gower = Gower(Config(feature_types={"city": "categorical_nominal"})).fit(data)
            >>> encoded = gower.transform(data)
            >>> encoded.index.equals(data.index) and encoded.columns.equals(data.columns)
            True

        """
        skipped, kernel = SKIPPING_OOR.get()
        skip_oor = skipped is self
        for_kernel = skip_oor and kernel
        self = as_fitted(self)  # noqa: PLW0642

        table = X if isinstance(X, pd.DataFrame) else _raw_table(X)
        plain = type(X) is np.ndarray and X.dtype.kind in "biuf"

        check_column_order(self, X)
        shape = table.shape
        if shape[1:] != (self.n_feats,):
            check_dense(X)
            msg = f"The model was fitted on {self.n_feats} columns, got shape {shape}."
            raise ValueError(msg)

        if isinstance(table, np.ndarray):
            names = self.fitted_columns
            by_column = not plain and shape[0] > _BLOCK
        else:
            names = table.columns
            by_column = True
        if not (skip_oor or self.skip_oor):
            enforce_oor_policy(
                X if plain else table,
                strategy=self.out_of_range,
                numeric_indices=self.numeric_indices,
                numeric_mins=self.numeric_mins,
                numeric_maxs=self.numeric_maxs,
                ratio_scale_indices=self.ratio_scale_indices,
                ratio_mins=self.ratio_mins,
                ratio_maxs=self.ratio_maxs,
                data_type=self.data_type,
                names=names,
            )

        def numeric(values: AnyArray, columns: list[int]) -> FloatArray:
            # Preserve NumPy's notifications, but let the kernel report errors.
            if for_kernel and np.geterr()["over"] != "raise":
                return numeric_values(values, columns, self.data_type, names)
            with np.errstate(over="ignore"):
                result = numeric_values(values, columns, self.data_type, names)
            if for_kernel:
                return result
            infinite = np.isinf(result)
            if infinite.any():
                j = columns[infinite.any(axis=0).argmax()]
                raise unstorable(self.feature_types[j], j)
            return result

        transformed_data: FloatArray = np.empty(shape, dtype=self.data_type)
        numbers: list[int] = []

        for col_idx_raw, ftype in sorted(self.feature_types.items()):
            col_idx = int(col_idx_raw)
            if col_idx in self.excluded_features:  # removed at fit: never read
                transformed_data[:, col_idx] = 0
                continue

            if not by_column and ftype in ("numeric", "ratio_scale_interval"):
                numbers.append(col_idx)
                continue

            col: AnyArray = (
                column_values(
                    table.iloc[:, col_idx],
                    keep_integers=bool(self.recoded)
                    or col_idx in self.time_code_counts
                    or issubclass(self.data_type, _FLOAT32),
                )
                if isinstance(table, pd.DataFrame)
                else table[:, col_idx]
            )

            if ftype == "binary_asymmetric":
                transformed_col = transform_binary_asymmetric(
                    col=col,
                    col_idx=col_idx,
                    metadata=self.binary_asymmetric_metadata[col_idx],
                    handle_unseen=self.handle_unseen_binary_asymmetric,
                    data_type=self.data_type,
                )

            elif ftype == "binary_symmetric":
                transformed_col = transform_binary_symmetric(
                    col=col,
                    col_idx=col_idx,
                    metadata=self.binary_symmetric_metadata[col_idx],
                    handle_unseen=self.handle_unseen_binary_symmetric,
                    data_type=self.data_type,
                )

            elif ftype == "categorical_ordinal":
                if col_idx not in self.ordinal_metadata:  # pragma: no cover
                    msg = f"Ordinal metadata missing for column {col_idx}"
                    raise ValueError(msg)

                transformed_col = transform_categorical_ordinal(
                    col=col,
                    col_idx=col_idx,
                    enc=self.ordinal_metadata[col_idx],
                    handle_unseen=self.handle_unseen_categorical_ordinal,
                    data_type=self.data_type,
                )

            elif ftype == "categorical_nominal":
                transformed_col = transform_categorical_nominal(
                    col=col,
                    col_idx=col_idx,
                    enc=self.nominal_metadata[col_idx],
                    handle_unseen=self.handle_unseen_categorical_nominal,
                    data_type=self.data_type,
                )
            else:
                transformed_col = numeric(col, [col_idx])

            with np.errstate(under="ignore"):
                transformed_data[:, col_idx] = transformed_col

        if isinstance(table, pd.DataFrame):
            return pd.DataFrame(
                transformed_data,
                columns=table.columns,
                index=table.index,
                copy=False,
            )

        for i in range(0, shape[0], _BLOCK) if numbers else ():
            source = X if type(X) is np.ndarray and plain else table
            block = source[i : i + _BLOCK, numbers]
            transformed_data[i : i + _BLOCK, numbers] = numeric(block, numbers)

        return transformed_data

    @overload
    def fit_transform(self, X: ArrayOrRows) -> FloatArray: ...

    @overload
    def fit_transform(self, X: pd.DataFrame) -> pd.DataFrame: ...

    def fit_transform(self, X: DataFrameOrArray) -> pd.DataFrame | FloatArray:
        """Fit the model and encode the same table.

        This runs ``fit`` and ``transform`` with their validation rules and
        warnings. With ``missing_strategy="raise_error"``, missing values in
        active columns raise an error at comparison time.

        Args:
            X (DataFrameOrArray): Dense table of shape ``(n_samples, n_features)``.

        Returns:
            pd.DataFrame | FloatArray: Encoded values in the model's precision.
            DataFrames keep their index and columns. Other inputs give a NumPy array.

        Raises:
            ValueError: If fitting or encoding rejects the data or settings.
            TypeError: If a numeric column holds complex numbers or an
                incompatible mix of dates, durations and numbers.
            NotImplementedError: If the requested half precision is unavailable.

        Example:
            >>> import numpy as np
            >>> from gower_metric import Config, Gower
            >>> cfg = Config(feature_types={0: "numeric"}, missing_strategy="raise_error")
            >>> gower = Gower(cfg)
            >>> rows = gower.fit_transform([[0], [1], [np.nan]])
            >>> bool(np.isnan(rows[2, 0]))
            True
            >>> gower(rows[0], rows[2])  # doctest: +ELLIPSIS
            Traceback (most recent call last):
                ...
            ValueError: Missing values detected after encoding at b[0] ...

        """
        own = unshared(self)
        if own is self:
            self._fit_for_transform(self.fit, X)
            return self.transform(X)

        previous = own._fitted_settings  # noqa: SLF001
        try:
            own._fit_for_transform(own.fit, X)  # noqa: SLF001
        finally:
            # Refusing sparse input leaves the fit untouched.
            if own._fitted_settings is not previous:  # noqa: SLF001
                publish(self, own if own.is_fitted else None)
            del previous  # release the old native config before transforming
        if type(self) is not Gower and SKIPPING_OOR.get()[0] is self:
            with temporary_skip_oor(own):
                return own.transform(X)
        return own.transform(X)

    def __call__(self, a: Record, b: Record) -> np.floating:
        """Compute the Gower distance between two records.

        Use the fitted column order for raw or encoded rows. A model fitted
        on a DataFrame checks for permuted column labels and Series indexes.
        Numeric inputs may be read as codes. Use ``transform`` to check raw
        labels before comparing them.

        Args:
            a (Record): Vector of shape ``(n_features,)`` or one row of shape
                ``(1, n_features)``.
            b (Record): Second record in either form.

        Returns:
            np.floating: Distance in [0, 1] in the model's precision, or
            ``np.nan`` if a required step has no comparable feature with
            positive weight.

        Raises:
            IllegalStateError: If the model has not been fitted.
            ValueError: For invalid records, rejected labels or values, or
                missing values in active columns with ``"raise_error"``.
            TypeError: If an active numeric column holds complex numbers.

        Warns:
            UserWarning: For unseen labels or out-of-range values when the
                corresponding policy is ``"warning"``.

        Example:
            >>> from gower_metric import Config, Gower
            >>> gower = Gower(Config(feature_types={0: "numeric"})).fit([[0], [4]])
            >>> float(gower([1], [[3]]))
            0.5

        """
        settings = self._fitted_settings
        if "data_type" not in settings:
            msg = "Must call .fit(X) before computing distances."
            raise IllegalStateError(msg)

        kernel = settings.get("cpp_config")
        dtype: FloatDType = settings["data_type"]
        try:
            if (
                kernel is not None
                and a.dtype.type is b.dtype.type is dtype  # type: ignore[union-attr]
                and not (isinstance(a, MaskedArray) or isinstance(b, MaskedArray))
            ):
                other = settings["missing_strategy"] != "max_dist" or not is_same(a, b)
                distance: np.floating = dtype(kernel.calculate_distance(a, b) * other)
                return distance
        except (AttributeError, TypeError):
            pass
        except ValueError:
            if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
                _check_record_sizes(len(settings["feature_types"]), a, b)
            raise
        self = as_fitted(self)  # noqa: PLW0642
        # A record is at 0 from itself, or at NaN if it has nothing to compare.
        other = self.missing_strategy != "max_dist" or not is_same(a, b, record=True)
        kernel = cast("NativeKernel", self.cpp_config)
        check_column_order(self, a, b)
        a_arr, b_arr = as_array(a), as_array(b)
        _check_record_sizes(self.n_feats, a_arr, b_arr)

        sure_x = as_encoded(self, a, a_arr, beside=b_arr)
        sure_y = as_encoded(self, b, b_arr, beside=a_arr)
        x, y = sure_x, sure_y
        if x is None:
            x = as_encoded(self, a, a_arr, alike=y is not None)
        if y is None:
            y = as_encoded(self, b, b_arr, alike=sure_x is not None)
        if x is None or y is None:  # beside a raw record, only sure codes are codes
            x, y = sure_x, sure_y
            raw_a, raw_b = self._row_cache.encode_pair(
                a if x is None else b,
                b if y is None else a,
                lambda rows: transform_for_kernel(self, rows),
                self.data_type,
            )
            x, y = raw_a if x is None else x, raw_b if y is None else y

        with np.errstate(over="ignore", under="ignore"):
            x = as_native(x, a, self).reshape(-1)
            y = as_native(y, b, self).reshape(-1)

        return self.data_type(kernel.calculate_distance(x, y) * other)
