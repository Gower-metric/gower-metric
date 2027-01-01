# Copyright (c) 2027 the gower-metric developers
# SPDX-License-Identifier: MIT

"""Tests for binary_*_value_order parameters (asymmetric + symmetric, parametrized)."""

from datetime import timedelta
from decimal import Decimal
from enum import Enum
from types import EllipsisType
from typing import Any

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from gower_metric import Config, Gower
from gower_metric.utils.matrix.distance import calculate_matrix
from tests.gower_api.precision.base import BaseTest

BINARY_TYPES = ["binary_asymmetric", "binary_symmetric"]
Answer = Enum("Answer", {"NO": "no", "YES": "yes"}, type=str)
DAYS = [pd.Timestamp(day).to_pydatetime() for day in ("2020-01-01", "2020-06-01")]
NUMPY_DAYS = [np.datetime64(day, "ns") for day in DAYS]


class TestBinaryValueOrder(BaseTest):
    """Value-order tests parametrized by binary type and float dtype."""

    @pytest.fixture(autouse=True, params=BINARY_TYPES)
    def setup_binary_type(self, request: pytest.FixtureRequest) -> None:
        self.binary_type: str = request.param

    def _config(
        self,
        feature_types: dict[int | str, str] | None = None,
        value_order: dict[int, list[Any]] | EllipsisType | None = ...,
        handle_unseen: str | None = None,
    ) -> Config:
        kw: dict[str, Any] = {"data_type": self.dtype}
        kw["feature_types"] = feature_types or {0: self.binary_type}
        if value_order is not ...:
            kw[f"{self.binary_type}_value_order"] = value_order
        if handle_unseen is not None:
            kw[f"handle_unseen_{self.binary_type}"] = handle_unseen
        return Config(**kw)

    def test_explicit_order_complete_fit(self) -> None:
        """Explicit ordering when training has both values."""
        X_train = np.array([["No"], ["Yes"], ["No"]], dtype=object)
        X_test = np.array([["Yes"], ["No"]], dtype=object)

        gower = Gower(self._config(value_order={0: ["No", "Yes"]})).fit(X_train)
        result = gower.transform(X_test)

        assert result[0, 0] == 1.0
        assert result[1, 0] == 0.0

    def test_explicit_order_degenerate_fit_sees_second_value(self) -> None:
        """Explicit ordering handles expected-but-not-yet-seen values."""
        X_train = np.array([["No"], ["No"]], dtype=object)
        X_test = np.array([["Yes"]], dtype=object)

        gower = Gower(self._config(value_order={0: ["No", "Yes"]})).fit(X_train)
        result = gower.transform(X_test)

        assert result[0, 0] == 1.0

    def test_explicit_order_unseen_value_can_be_missing(self) -> None:
        """A value outside the explicit order follows the handle_unseen option."""
        X_train = np.array([["No"], ["Yes"]], dtype=object)
        X_test = np.array([["Maybe"]], dtype=object)

        gower = Gower(
            self._config(value_order={0: ["No", "Yes"]}, handle_unseen="missing"),
        ).fit(X_train)

        assert np.isnan(gower.transform(X_test)[0, 0])

    def test_explicit_order_violation_raises_by_default(self) -> None:
        """A value outside the explicit order is an error unless told otherwise."""
        X_train = np.array([["A"], ["B"]], dtype=object)
        X_test = np.array([["C"]], dtype=object)

        gower = Gower(self._config(value_order={0: ["A", "B"]})).fit(X_train)

        with pytest.raises(
            ValueError,
            match=rf"Value 'C' in column 0 violates {self.binary_type}_value_order",
        ):
            gower.transform(X_test)

    @pytest.mark.parametrize(
        ("labels", "order"),
        [
            (list(Answer), list(Answer)),
            ([("a", 1), ("b", 2)], [("a", 1), ("b", 2)]),
            ([b"\x00", b"\x01"], [b"\x00", b"\x01"]),
            (["a\0a", "a\0b"], ["a\0a", "a\0b"]),
            (DAYS, [np.datetime64(day) for day in DAYS]),
            (NUMPY_DAYS, NUMPY_DAYS),
            ([Decimal(0), Decimal(1)], list(np.unique([0, 1]))),
        ],
    )
    def test_labels_numpy_reads_in_its_own_way(
        self,
        labels: list[Any],
        order: list[Any],
    ) -> None:
        """Every path finds a label that NumPy would unpack, cut or convert."""
        gap = np.float64("nan")
        X = pd.DataFrame({0: pd.Series([*labels, gap, labels[1]], dtype=object)})
        gower = Gower(self._config(value_order={0: order})).fit(X)

        codes = np.asarray(gower.transform(X))

        np.testing.assert_array_equal(codes[:, 0], [0, 1, np.nan, 1])
        assert calculate_matrix(gower, X)[0, 1] == 1
        assert gower(X.iloc[0], X.iloc[1]) == 1
        assert np.isnan(np.asarray(gower.transform(pd.DataFrame({0: [np.nan]})))).all()
        if self.binary_type == "binary_symmetric":  # the same without an order
            found = np.asarray(Gower(self._config()).fit_transform(X))
            np.testing.assert_array_equal(found, codes)

    @pytest.mark.parametrize(
        ("dtype", "labels"),
        [
            ("datetime64[ns]", DAYS),
            ("timedelta64[ns]", [day - DAYS[0] for day in DAYS]),
        ],
    )
    def test_nanosecond_column_matches_python_labels(
        self,
        dtype: str,
        labels: list[Any],
    ) -> None:
        """A column in nanoseconds is found by datetime and timedelta labels."""
        X = pd.DataFrame({0: pd.Series([*labels, None], dtype=dtype)})

        gower = Gower(self._config(value_order={0: labels})).fit(X)

        np.testing.assert_array_equal(gower.transform(X), [[0], [1], [np.nan]])
        cells = X.dropna().to_numpy(dtype=dtype)[:, 0]
        assert gower([cells[0]], [cells[1]]) == 1  # one NumPy value at a time

    def test_timedelta_column_matches_numpy_labels(self) -> None:
        """NumPy timedelta labels find the values of a nanosecond column."""
        labels = list(np.array([0, 1000], dtype="timedelta64[ns]"))
        X = pd.DataFrame({0: pd.Series(labels, dtype="timedelta64[ns]")})

        codes = Gower(self._config(value_order={0: labels})).fit_transform(X)

        np.testing.assert_array_equal(codes, [[0], [1]])

    def test_label_that_pandas_cannot_hold(self) -> None:
        """A span too long for pandas does not hide the other label."""
        order = [timedelta.max, DAYS[1] - DAYS[0]]
        X = pd.DataFrame({0: pd.Series([order[1], None], dtype="timedelta64[s]")})

        codes = Gower(self._config(value_order={0: order})).fit_transform(X)

        np.testing.assert_array_equal(codes, [[1], [np.nan]])

    def test_nanosecond_array_matches_numpy_labels(self) -> None:
        """An array of dates in nanoseconds is read like the fitted table."""
        X = pd.DataFrame({0: pd.Series(DAYS, dtype="datetime64[ns]")})
        gower = Gower(self._config(value_order={0: NUMPY_DAYS})).fit(X)

        np.testing.assert_array_equal(gower.transform(X.to_numpy()), [[0], [1]])

    def test_text_that_differs_after_a_zero_byte(self) -> None:
        """A text outside the order is refused at fit (pandas 2 merged the two)."""
        X = np.array([["a\0a"], ["a\0c"]], dtype=object)

        with pytest.raises(ValueError, match="contains unexpected values"):
            Gower(self._config(value_order={0: ["a\0a", "a\0b"]})).fit(X)

    def test_number_and_text_look_different_in_messages(self) -> None:
        """A message shows the number 1 and the text '1' as two values."""
        X_train = np.array([["0"], ["1"]], dtype=object)
        gower = Gower(self._config(value_order={0: ["0", "1"]})).fit(X_train)

        with pytest.raises(ValueError, match=r"Value 1 in .* one of \['0', '1'\]"):
            gower.transform(np.array([[1]], dtype=object))
        if self.binary_type == "binary_asymmetric":
            with pytest.raises(ValueError, match=r"coded as \[1, 2\].*not as text"):
                Gower(self._config()).fit(np.array([[1], [2]], dtype=object))

    def test_explicit_order_training_has_unexpected_value(self) -> None:
        """Training data with unexpected values raises error."""
        X_train = np.array([["No"], ["Maybe"]], dtype=object)

        with pytest.raises(
            ValueError,
            match=r"contains unexpected values.*Maybe.*Expected values",
        ):
            Gower(self._config(value_order={0: ["No", "Yes"]})).fit(X_train)

    def test_explicit_order_reversed_maintains_consistency(self) -> None:
        """Explicit ordering is not affected by data order."""
        cfg = self._config(value_order={0: ["No", "Yes"]})

        gower1 = Gower(cfg).fit(np.array([["Yes"], ["No"]], dtype=object))
        result1 = gower1.transform(np.array([["No"], ["Yes"]], dtype=object))

        gower2 = Gower(cfg).fit(np.array([["No"], ["Yes"]], dtype=object))
        result2 = gower2.transform(np.array([["No"], ["Yes"]], dtype=object))

        np.testing.assert_array_equal(result1, result2)
        assert result1[0, 0] == 0.0
        assert result1[1, 0] == 1.0

    def test_explicit_order_with_pandas_dataframe(self) -> None:
        """Explicit ordering works with pandas DataFrame."""
        X_train = pd.DataFrame({"col": ["No"]})
        X_test = pd.DataFrame({"col": ["Yes"]})

        gower = Gower(self._config(value_order={0: ["No", "Yes"]})).fit(X_train)
        result = gower.transform(X_test)

        assert result.iloc[0, 0] == 1.0  # type: ignore[union-attr]

    def test_auto_detect_without_explicit_order(self) -> None:
        """Auto-detection works when no explicit order provided."""
        if self.binary_type == "binary_asymmetric":
            with pytest.raises(
                ValueError,
                match="not clear which value means 'present'",
            ):
                Gower(self._config()).fit(np.array([["A"], ["A"]], dtype=object))
            return
        X_train = np.array([["A"], ["B"]], dtype=object)
        X_test = np.array([["A"], ["B"]], dtype=object)

        gower = Gower(self._config()).fit(X_train)
        result = gower.transform(X_test)

        assert result[0, 0] == 0.0
        assert result[1, 0] == 1.0

    def test_auto_detect_unseen_respects_strategy(self) -> None:
        """Auto-detection respects handle_unseen strategy."""
        if self.binary_type == "binary_asymmetric":
            with pytest.raises(
                ValueError,
                match="not clear which value means 'present'",
            ):
                Gower(self._config(handle_unseen="missing")).fit(
                    np.array([["A"], ["A"]], dtype=object),
                )
            return
        X_train = np.array([["A"], ["A"]], dtype=object)
        X_test = np.array([["B"]], dtype=object)

        gower = Gower(self._config(handle_unseen="missing")).fit(X_train)
        result = gower.transform(X_test)

        assert np.isnan(result[0, 0])

    def test_auto_detect_raises_on_too_many_total_values(self) -> None:
        """Auto-detection raises error when total unique values > 2."""
        if self.binary_type == "binary_asymmetric":
            with pytest.raises(
                ValueError,
                match="not clear which value means 'present'",
            ):
                Gower(self._config(handle_unseen="missing")).fit(
                    np.array([["A"], ["A"]], dtype=object),
                )
            return
        short_type = self.binary_type.replace("binary_", "")
        X_train = np.array([["A"], ["A"]], dtype=object)
        X_test = np.array([["B"], ["C"]], dtype=object)

        gower = Gower(self._config(handle_unseen="error")).fit(X_train)

        with pytest.raises(
            ValueError,
            match=rf"Binary {short_type} column 0 has 3 unique values total.*fitted: \['A'\], unseen: \['B', 'C'\]",
        ):
            gower.transform(X_test)


class TestBinaryValueOrderValidation(BaseTest):
    """Config validation tests parametrized by binary type and float dtype."""

    @pytest.fixture(autouse=True, params=BINARY_TYPES)
    def setup_binary_type(self, request: pytest.FixtureRequest) -> None:
        self.binary_type: str = request.param

    def _config(self, **kw: Any) -> Config:
        cfg_kw: dict[str, Any] = {"data_type": self.dtype}
        cfg_kw.update(kw)
        return Config(**cfg_kw)

    @pytest.mark.parametrize("order", [[None, "No"], ["Yes", np.nan], [pd.NA, "No"]])
    def test_validation_missing_value(self, order: list[object]) -> None:
        """A missing value cannot be one of the two levels."""
        with pytest.raises(ValidationError, match="not missing"):
            self._config(
                feature_types={0: self.binary_type},
                **{f"{self.binary_type}_value_order": {0: order}},
            )

    def test_validation_wrong_number_of_values(self) -> None:
        with pytest.raises(ValidationError, match=r"must have exactly 2 values"):
            self._config(
                feature_types={0: self.binary_type},
                **{f"{self.binary_type}_value_order": {0: ["Only", "One", "Three"]}},
            )

    def test_validation_single_value(self) -> None:
        with pytest.raises(ValidationError, match=r"must have exactly 2 values"):
            self._config(
                feature_types={0: self.binary_type},
                **{f"{self.binary_type}_value_order": {0: ["OnlyOne"]}},
            )

    def test_validation_duplicate_values(self) -> None:
        with pytest.raises(ValidationError, match=r"must be unique"):
            self._config(
                feature_types={0: self.binary_type},
                **{f"{self.binary_type}_value_order": {0: ["Same", "Same"]}},
            )

    def test_validation_non_binary_column(self) -> None:
        with pytest.raises(
            ValidationError,
            match=rf"{self.binary_type}.*feature_types",
        ):
            self._config(
                feature_types={0: "categorical_nominal"},
                **{f"{self.binary_type}_value_order": {0: ["A", "B"]}},
            )

    def test_validation_not_a_list(self) -> None:
        with pytest.raises(ValidationError, match=r"not allowed as a Sequence value"):
            self._config(
                feature_types={0: self.binary_type},
                **{f"{self.binary_type}_value_order": {0: "NotAList"}},
            )

    def test_validation_none_is_valid(self) -> None:
        cfg = self._config(
            feature_types={0: self.binary_type},
            **{f"{self.binary_type}_value_order": None},
        )
        assert getattr(cfg, f"{self.binary_type}_value_order") is None

    def test_validation_multiple_columns(self) -> None:
        cfg = self._config(
            feature_types={
                0: self.binary_type,
                1: self.binary_type,
                2: "categorical_nominal",
            },
            **{
                f"{self.binary_type}_value_order": {
                    0: ["No", "Yes"],
                    1: [False, True],
                },
            },
        )
        vo = getattr(cfg, f"{self.binary_type}_value_order")
        assert vo[0] == ["No", "Yes"]
        assert vo[1] == [False, True]

    def test_partial_order(self) -> None:
        """Only the first column has a declared order, including an unseen label."""
        cfg = self._config(
            feature_types={0: self.binary_type, 1: self.binary_type},
            **{f"{self.binary_type}_value_order": {0: ("no", "yes")}},
        )
        a, b = ("a", "b") if self.binary_type == "binary_symmetric" else (0, 1)
        gower = Gower(cfg).fit([["no", b], ["no", a]])

        codes = gower.transform([["yes", a], ["no", b]])

        np.testing.assert_array_equal(codes, [[1, 0], [0, 1]])
