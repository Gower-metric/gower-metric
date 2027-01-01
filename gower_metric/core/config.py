# Copyright (c) 2027 the gower-metric developers
# SPDX-License-Identifier: MIT

import math
import operator
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import timedelta
from functools import total_ordering
from typing import TYPE_CHECKING, Any, Literal, cast, get_args

import numpy as np
import pandas as pd
from pydantic import (
    BaseModel,
    Field,
    ValidationInfo,
    field_validator,
    model_validator,
)
from pydantic.types import StrictBool

if TYPE_CHECKING:
    from typing import SupportsIndex

FeatureType = Literal[
    "numeric",
    "categorical_nominal",
    "categorical_ordinal",
    "binary_asymmetric",
    "binary_symmetric",
    "ratio_scale_interval",
]
UnseenStrategy = Literal["warning", "error", "missing"]
OutOfRangeStrategy = Literal["clip", "warning", "error"]
WeightsType = Literal["uniform"] | Mapping[Any, float]
FeatureTypes = Mapping[Any, str]
OrdinalValueOrders = Mapping[Any, Sequence[str]]
BinaryValueOrders = Mapping[Any, Sequence[object]]


MAX_BINARY_UNIQUE_VALUES = 2
_FLOAT_TYPES: tuple[type[np.floating], ...] = (
    np.float16,
    np.float32,
    np.float64,
    np.longdouble,
)


@total_ordering
@dataclass(frozen=True, slots=True)
class DurationLabel:
    """Keep durations distinct from numeric labels with the same tick count."""

    calendar: bool
    value: Any
    use_count: bool = field(default=False, compare=False)

    def __lt__(self, other: object) -> bool:
        """Sort durations before numbers and keep calendar units together."""
        if not isinstance(other, DurationLabel):
            return True
        return (self.calendar, self.value) < (other.calendar, other.value)

    def __repr__(self) -> str:
        """Show the input label in diagnostics."""
        return repr(self.value)


def duration_label(value: object) -> object:
    """Keep months and years separate from fixed durations and numbers."""
    if not isinstance(value, (np.timedelta64, timedelta)):
        return value
    unit = (
        np.datetime_data(value.dtype)[0] if isinstance(value, np.timedelta64) else None
    )
    return DurationLabel(unit in ("M", "Y"), value)


def check_binary_values(
    binary_type: str,
    col_idx: object,
    values: Sequence[Any],
) -> None:
    """Check a binary order at configuration time and again when fitting."""
    expected_binary_values = MAX_BINARY_UNIQUE_VALUES
    if len(values) != expected_binary_values:
        msg = (
            f"Binary {binary_type} column {col_idx} must have exactly {expected_binary_values} values in order, "
            f"got {len(values)}: {values}"
        )
        raise ValueError(msg)

    try:
        # A NumPy duration may compare equal to its integer tick count.
        unique = len(set(map(duration_label, values)))
    except (TypeError, ValueError, OverflowError) as error:
        msg = (
            f"Binary {binary_type} values for column {col_idx} "
            "must be hashable and comparable."
        )
        raise ValueError(msg) from error
    if unique != expected_binary_values or any(map(pd.isna, values)):
        msg = f"Binary {binary_type} values for column {col_idx} must be unique and not missing, got {values}"
        raise ValueError(msg)


class Config(BaseModel, extra="forbid"):
    """Configure a Gower model for a dense table.

    Use the same column keys in each value order as in ``feature_types``.
    A binary order can cover any subset of columns of that type. Each pair
    must contain distinct, non-missing labels. Both are valid after fitting,
    even if only one occurs in the training data.

    For unseen values, all four ``handle_unseen_*`` settings accept ``"error"``
    (raise ``ValueError``, the default), ``"missing"`` (encode as missing) or
    ``"warning"`` (encode as missing and emit a ``UserWarning``).

    Args:
        feature_types (FeatureTypes): Map every column to ``"numeric"``,
            ``"ratio_scale_interval"``, ``"categorical_nominal"``,
            ``"categorical_ordinal"``, ``"binary_symmetric"`` or
            ``"binary_asymmetric"``. Use zero-based positions or DataFrame
            column names. Integer keys always refer to positions.
        feature_weights (WeightsType | None): Finite, non-negative weights by
            position or name. Unspecified columns get weight 1. The default
            ``{}``, ``None`` and ``"uniform"`` give every column weight 1.
        data_type (type[np.floating] | None): Precision for encoding and
            comparisons. The model uses ``np.float32`` by default and for
            ``None``. Use ``np.float64`` for more precision or ``np.float16``
            on builds with native half precision.
        scale_method (str): Scale numeric and ratio columns by their
            ``"range"`` (default) or interquartile range (``"iqr"``).
        discretization (str | None): Use a ``"silverman"`` or ``"knn"`` window
            per numeric or ratio column. Default ``None`` disables both.
        silverman_constant (float): Positive finite multiplier for
            ``"silverman"``. Only this method accepts a value other than
            ``1.06``. See equation 8 in `D'Orazio (2021) <https://arxiv.org/abs/2101.02481>`_
            and `R's bandwidth selectors <https://stat.ethz.ch/R-manual/R-devel/library/stats/html/bandwidth.html>`_.
        missing_strategy (str): When comparing records, skip missing features
            (``"ignore"``, default), count a missing feature as a full difference
            (``"max_dist"``) or raise ``ValueError`` (``"raise_error"``).
            With ``"max_dist"``, inputs recognized as the same record have
            distance zero when defined. Excluded columns are
            skipped even with ``"raise_error"``.
        categorical_ordinal_values_order (OrdinalValueOrders | None): Give
            every ordinal column a nonempty sequence of distinct string labels
            from lowest to highest. Omit this setting if there are no ordinal columns.
        categorical_ordinal_calculation_type (str): Use ``"kaufman"`` (default)
            or ``"podani"``. The former ranks only observed levels.
        k_neighbors (int | None): Positive step for the package's ``"knn"``
            heuristic. Set it only with ``discretization="knn"``. The window
            starts at the median gap between sorted values
            k places apart. With n observed values, ``None`` uses the integer
            part of the square root of n. For n > 1, k is capped at n - 1.
        conditional_distances (bool): Compare binary and nominal features
            first, then numeric, ratio and ordinal features if the first
            distance is within the threshold. Both groups must have a usable
            feature with positive weight. Default ``False``.
        conditional_distances_threshold_coeff (int): Positive numerator of
            the fixed threshold. The denominator counts retained binary and
            nominal features with positive weight. A distance above the threshold
            gives 1. Changing the default of 1 requires ``conditional_distances=True``.
        handle_unseen_binary_asymmetric (UnseenStrategy): How to treat
            unknown presence or absence labels after fitting.
        binary_asymmetric_value_order (BinaryValueOrders | None): Pairs in
            absent, present order, e.g. ``{0: ("no", "yes")}``. Columns without
            an order require numeric 0/1 or False/True. Default ``None``.
        handle_unseen_binary_symmetric (UnseenStrategy): How to treat
            unknown symmetric binary labels after fitting.
        binary_symmetric_value_order (BinaryValueOrders | None): Optional label
            pairs. For columns without an order, fit learns up to two
            sortable labels from the data. Default ``None``.
        handle_unseen_categorical_nominal (UnseenStrategy): How to treat
            nominal labels absent from the fitted data.
        handle_unseen_categorical_ordinal (UnseenStrategy): How to treat
            undeclared levels. With ``"kaufman"``, a declared level absent
            from the fitted data also counts as unseen during transformation.
        out_of_range (OutOfRangeStrategy): For numeric and ratio values outside
            the model bounds, raise ``ValueError`` (``"error"``, default), warn
            (``"warning"``) or proceed silently (``"clip"``). The last two limit
            distances to [0, 1] and leave the values in ``transform`` unclipped.
        skip_out_of_range_validation (bool): Skip range errors and warnings.
            Active numeric and ratio columns still reject infinity. Default ``False``.

    Raises:
        ValueError: If a setting is invalid or incompatible with another setting.

    """

    feature_types: FeatureTypes
    feature_weights: WeightsType | None = {}
    data_type: type[np.floating] | None = np.float32
    scale_method: Literal["range", "iqr"] = "range"
    discretization: Literal["silverman", "knn"] | None = None
    silverman_constant: float = Field(default=1.06, gt=0, allow_inf_nan=False)
    missing_strategy: Literal["ignore", "max_dist", "raise_error"] = "ignore"
    categorical_ordinal_values_order: OrdinalValueOrders | None = Field(
        default={},
        validate_default=True,
    )
    categorical_ordinal_calculation_type: Literal["kaufman", "podani"] = "kaufman"
    k_neighbors: int | None = Field(default=None, ge=1)
    conditional_distances: bool = False
    conditional_distances_threshold_coeff: int = 1
    handle_unseen_binary_asymmetric: UnseenStrategy = "error"
    binary_asymmetric_value_order: BinaryValueOrders | None = None
    handle_unseen_binary_symmetric: UnseenStrategy = "error"
    binary_symmetric_value_order: BinaryValueOrders | None = None
    handle_unseen_categorical_nominal: UnseenStrategy = "error"
    handle_unseen_categorical_ordinal: UnseenStrategy = "error"
    out_of_range: OutOfRangeStrategy = "error"
    skip_out_of_range_validation: StrictBool = False

    @field_validator("feature_types")
    @classmethod
    def check_feature_types(cls, v: FeatureTypes) -> FeatureTypes:
        """Validate that all provided feature types are supported.

        Args:
            v (FeatureTypes): Mapping of features to their types.

        Returns:
            FeatureTypes: The validated mapping, numpy keys made int or str.

        Raises:
            ValueError: If a key is not a str or an integer, or an unsupported
                feature type is encountered.

        """
        valid_types = set(get_args(FeatureType))
        checked: dict[int | str, str] = {}
        for key, val in v.items():
            whole = int(key) if isinstance(key, float) and key.is_integer() else key
            try:
                column = (
                    str.__str__(whole)
                    if isinstance(whole, str)
                    else operator.index(cast("SupportsIndex", whole))
                )
            except TypeError:
                msg = f"Invalid key {key!r}: must be a column name (str) or position (int)"
                raise ValueError(msg) from None
            if val not in valid_types:
                msg = (
                    f"Invalid feature type '{val}' for key '{column}'. "
                    f"Must be one of {valid_types}"
                )
                raise ValueError(msg)
            checked[column] = val
        return checked

    @field_validator("data_type")
    @classmethod
    def check_data_type(cls, v: type[np.floating] | None) -> type[np.floating] | None:
        """Require a concrete floating-point type."""
        if v is not None and not issubclass(v, _FLOAT_TYPES):
            msg = "data_type must be a concrete type such as numpy.float32 or numpy.float64."
            raise ValueError(msg)
        return v

    @model_validator(mode="after")
    def check_silverman_constant(self) -> "Config":
        """Reject non-default settings that the selected methods would ignore.

        Returns:
            Config: The validated config instance.

        Raises:
            ValueError: If a setting requires another method.

        """
        if (
            self.silverman_constant != Config.model_fields["silverman_constant"].default
            and self.discretization != "silverman"
        ):
            msg = (
                "silverman_constant requires discretization='silverman', "
                f"got discretization={self.discretization!r}"
            )
            raise ValueError(msg)
        if self.k_neighbors is not None and self.discretization != "knn":
            msg = (
                "k_neighbors require discretization='knn', "
                f"got discretization={self.discretization!r}"
            )
            raise ValueError(msg)
        if (
            self.conditional_distances_threshold_coeff != 1
            and not self.conditional_distances
        ):
            msg = "conditional_distances_threshold_coeff requires conditional_distances=True."
            raise ValueError(msg)
        return self

    @field_validator("categorical_ordinal_values_order")
    @classmethod
    def check_ordinal_orders(
        cls,
        v: OrdinalValueOrders | None,
        info: ValidationInfo,
    ) -> OrdinalValueOrders | None:
        """Verify that value orders are defined for all categorical ordinal columns.

        Args:
            v (OrdinalValueOrders | None): The order definitions to check.
            info (ValidationInfo): Validation context containing feature types.

        Returns:
            OrdinalValueOrders | None: The validated order definitions.

        Raises:
            ValueError: If any categorical ordinal column is missing an order definition,
                or another column has one.

        """
        if not info.data:  # pragma: no cover
            return v

        ord_cols = {
            k
            for k, t in info.data.get("feature_types", {}).items()
            if t == "categorical_ordinal"
        }
        if ord_cols:
            if not v:
                msg = f"Categorical ordinal columns {ord_cols} must have a values order defined."
                raise ValueError(msg)
            missing = ord_cols - v.keys()
            if missing:
                msg = f"Missing order definitions for columns: {missing}"
                raise ValueError(msg)
            for col_key, order_list in v.items():
                if len(order_list) == 0:
                    msg = f"Empty values order for column '{col_key}'. At least one ordinal level is required."
                    raise ValueError(msg)
        extra_cols = {*(v or {})} - ord_cols
        if extra_cols and "feature_types" in info.data:
            msg = f"categorical_ordinal_values_order contains non-categorical_ordinal columns: {extra_cols}."
            raise ValueError(msg)
        return v

    @field_validator("conditional_distances")
    @classmethod
    def check_conditional_distances(
        cls,
        v: bool,
        info: ValidationInfo,
    ) -> bool:
        """Validate the conditional distances flag and check prerequisites.

        Args:
            v (bool): The flag value to check.
            info (ValidationInfo): Validation context containing feature types.

        Returns:
            bool: The validated flag.

        Raises:
            ValueError: If prerequisites (mixed data types) are not met when enabled.

        """
        if v and "feature_types" in info.data:
            types = info.data["feature_types"].values()
            first = {"binary_symmetric", "binary_asymmetric", "categorical_nominal"}
            second = {"numeric", "ratio_scale_interval", "categorical_ordinal"}
            if not any(t in first for t in types) or not any(
                t in second for t in types
            ):
                msg = (
                    "For conditional distances at least one binary or "
                    "categorical_nominal feature (first step) and at least one "
                    "numeric, ratio_scale_interval or categorical_ordinal "
                    "feature (second step) must be present"
                )
                raise ValueError(msg)
        return v

    @field_validator("feature_weights")
    @classmethod
    def check_feature_weights(
        cls,
        v: "WeightsType | None",
    ) -> "WeightsType | None":
        """Reject negative feature weights and keys that are no column.

        Args:
            v (WeightsType | None): The weights to check.

        Returns:
            WeightsType | None: The validated weights, numpy keys made int or str.

        Raises:
            ValueError: If a key is not a str or an integer, or any weight is
                negative or not finite.

        """
        if not isinstance(v, Mapping):
            return v

        # the keys follow the rules for the keys of feature_types
        check = Config.check_feature_types
        v = {c: w for k, w in v.items() for c in check({k: "numeric"})}
        bad = {k: w for k, w in v.items() if not math.isfinite(w) or w < 0}
        if bad:
            msg = (
                "feature_weights must be finite and non-negative; "
                f"got {bad}. Gower's coefficient is only well behaved for "
                "w_k >= 0, and negative weights can produce negative distances."
            )
            raise ValueError(msg)
        return v

    @field_validator("conditional_distances_threshold_coeff")
    @classmethod
    def check_threshold_coeff(cls, v: int) -> int:
        """Validate the threshold coefficient for conditional distances.

        Args:
            v (int): The coefficient to check.

        Returns:
            int: The validated coefficient.

        Raises:
            ValueError: If the coefficient is less than 1.

        """
        if v < 1:
            msg = f"conditional_distances_threshold_coeff must be at least 1, got {v}"
            raise ValueError(msg)
        return v

    @staticmethod
    def _check_binary_value_order(
        v: BinaryValueOrders | None,
        info: ValidationInfo,
        binary_type: str,
    ) -> BinaryValueOrders | None:
        """Verify that binary value orders contain exactly 2 unique values per column.

        Args:
            v (BinaryValueOrders | None): The binary value order definitions.
            info (ValidationInfo): Validation context containing feature types.
            binary_type (str): The binary feature type name (e.g. 'binary_asymmetric').

        Returns:
            BinaryValueOrders | None: The validated order definitions.

        Raises:
            ValueError: If any binary column order doesn't have exactly 2 values.

        """
        if v is None:
            return v

        for col_idx, values in v.items():
            check_binary_values(binary_type, col_idx, values)

        if "feature_types" not in info.data:
            return v

        binary_cols = {
            k for k, t in info.data["feature_types"].items() if t == binary_type
        }
        extra_cols = v.keys() - binary_cols
        if extra_cols:
            msg = (
                f"Invalid keys {extra_cols} in {binary_type}_value_order. Use the "
                f"same keys as in feature_types for {binary_type}: {binary_cols or 'none'}."
            )
            raise ValueError(msg)

        return v

    @field_validator("binary_asymmetric_value_order")
    @classmethod
    def check_binary_asymmetric_value_order(
        cls,
        v: BinaryValueOrders | None,
        info: ValidationInfo,
    ) -> BinaryValueOrders | None:
        """Validate binary asymmetric value order definitions."""
        return cls._check_binary_value_order(v, info, "binary_asymmetric")

    @field_validator("binary_symmetric_value_order")
    @classmethod
    def check_binary_symmetric_value_order(
        cls,
        v: BinaryValueOrders | None,
        info: ValidationInfo,
    ) -> BinaryValueOrders | None:
        """Validate binary symmetric value order definitions."""
        return cls._check_binary_value_order(v, info, "binary_symmetric")
