# Copyright (c) 2027 the gower-metric developers
# SPDX-License-Identifier: MIT

"""Tests for handle_unseen_binary_asymmetric and handle_unseen_binary_symmetric parameters."""

import warnings
from types import EllipsisType
from typing import Any

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from gower_metric import Config, Gower
from gower_metric.utils.matrix.distance import calculate_matrix

BINARY_TYPES = ["binary_asymmetric", "binary_symmetric"]
SYMMETRIC_ONLY = pytest.mark.parametrize(
    "setup_binary_type",
    ["binary_symmetric"],
    indirect=True,
)


def _config(
    binary_type: str,
    strategy: str | EllipsisType | None = ...,
    **extra: Any,
) -> Config:
    """Build a Config for a single binary column with the given unseen strategy."""
    kw: dict[str, Any] = {"feature_types": extra.pop("feature_types", {0: binary_type})}
    if strategy is not ...:
        kw[f"handle_unseen_{binary_type}"] = strategy
    kw.update(extra)
    return Config(**kw)


def test_asymmetric_codes_need_not_both_occur_in_fit() -> None:
    gower = Gower(_config("binary_asymmetric")).fit([[0], [0]])
    np.testing.assert_array_equal(gower.transform([[1]]), [[1]])
    with pytest.raises(
        ValueError,
        match=r"counting both valid codes, has 3 unique values total "
        r"\(valid codes: \[0, 1\], unseen: \[2\]\)",
    ):
        gower.transform([[2]])


class TestHandleUnseenBinary:
    """Test unseen value handling for binary features (asymmetric + symmetric)."""

    @pytest.fixture(autouse=True, params=BINARY_TYPES)
    def setup_binary_type(self, request: pytest.FixtureRequest) -> None:
        self.binary_type: str = request.param

    @SYMMETRIC_ONLY
    def test_strategy_error_raises_on_unseen_value(self) -> None:
        """handle_unseen='error' raises ValueError on unseen value."""
        X_train = np.array([["A"], ["A"], ["A"]], dtype=object)
        X_test = np.array([["A"], ["B"]], dtype=object)

        gower = Gower(_config(self.binary_type, "error")).fit(X_train)

        with pytest.raises(
            ValueError,
            match=r"Value 'B' in column 0 not found in fitted binary mapping",
        ):
            gower.transform(X_test)

    @SYMMETRIC_ONLY
    def test_strategy_warning_maps_to_nan(self) -> None:
        """handle_unseen='warning' maps unseen to NaN with warning."""
        X_train = np.array([["A"], ["A"], ["A"]], dtype=object)
        X_test = np.array([["A"], ["B"]], dtype=object)

        gower = Gower(_config(self.binary_type, "warning")).fit(X_train)

        with pytest.warns(
            UserWarning,
            match=r"Value 'B' in column 0 not found.*Treating as missing",
        ):
            result = gower.transform(X_test)

        assert result[0, 0] == 0.0
        assert np.isnan(result[1, 0])

    @SYMMETRIC_ONLY
    def test_strategy_missing_maps_to_nan_silently(self) -> None:
        """handle_unseen='missing' maps unseen to NaN without warning."""
        X_train = np.array([["A"], ["A"]], dtype=object)
        X_test = np.array([["A"], ["B"]], dtype=object)

        gower = Gower(_config(self.binary_type, "missing")).fit(X_train)
        result = gower.transform(X_test)

        assert result[0, 0] == 0.0
        assert np.isnan(result[1, 0])

    @SYMMETRIC_ONLY
    def test_default_strategy_is_error(self) -> None:
        """Default strategy is 'error' — unseen value raises ValueError."""
        X_train = np.array([["Yes"], ["Yes"]], dtype=object)
        X_test = np.array([["No"]], dtype=object)

        gower = Gower(_config(self.binary_type)).fit(X_train)

        with pytest.raises(
            ValueError,
            match=r"Value 'No' in column 0 not found in fitted binary mapping",
        ):
            gower.transform(X_test)

    def test_complete_fit_with_strategy_error(self) -> None:
        """Third value after complete fit violates binary constraint."""
        X_train = np.array([[0], [1], [0], [1]], dtype=object)
        X_test = np.array([[2]], dtype=object)

        gower = Gower(_config(self.binary_type, "error")).fit(X_train)

        with pytest.raises(ValueError, match=r"has 3 unique values total"):
            gower.transform(X_test)

    def test_native_error_lists_the_valid_codes(self) -> None:
        order = {f"{self.binary_type}_value_order": {0: [9, -3]}}
        gower = Gower(_config(self.binary_type, "error", **order)).fit([[-3], [-3]])
        rows = np.array([[-3], [2]], dtype=np.float32)
        with pytest.raises(
            ValueError,
            match=r"Unseen value 2 .*Valid codes: \[-3, 9\]",
        ):
            calculate_matrix(gower, rows)

    def test_complete_fit_with_strategy_missing(self) -> None:
        """A third value is a missing value with the 'missing' strategy."""
        X_train = np.array([[0], [1], [0], [1]], dtype=object)
        X_test = np.array([[1], [2]], dtype=object)

        gower = Gower(_config(self.binary_type, "missing")).fit(X_train)

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            codes = gower.transform(X_test)

        np.testing.assert_array_equal(codes, [[1], [np.nan]])

    @pytest.mark.parametrize("order", [None, {0: [0, 1]}])
    @pytest.mark.parametrize("dtype", [object, float])
    def test_third_value_is_missing_on_every_path(
        self,
        dtype: Any,
        order: dict[int, list[int]] | None,
    ) -> None:
        """Tables of objects and of numbers read a third value as a missing one."""
        X = np.array([[0, 0.0], [1, 1.0], [1, 0.5]], dtype=dtype)
        third = np.array([[0, 0.0], [1, 1.0], [2, 0.5]], dtype=dtype)
        gap = np.array([[0, 0.0], [1, 1.0], [np.nan, 0.5]], dtype=dtype)
        config = _config(
            self.binary_type,
            "warning",
            feature_types={0: self.binary_type, 1: "numeric"},
            **{f"{self.binary_type}_value_order": order},
        )
        gower = Gower(config).fit(X)
        expected = calculate_matrix(gower, gap)

        with pytest.warns(UserWarning, match="as missing"):
            matrix = calculate_matrix(gower, third)
        with pytest.warns(UserWarning, match="as missing"):
            pair = gower(third[1], third[2])

        np.testing.assert_array_equal(matrix, expected)
        assert pair == expected[1, 2]

        setattr(config, f"handle_unseen_{self.binary_type}", "missing")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            matrix = calculate_matrix(Gower(config).fit(X), third)
        np.testing.assert_array_equal(matrix, expected)

    def test_values_of_two_types(self) -> None:
        """Text in a column of booleans is a third value like any other."""
        X_train = np.array([[True], [False]], dtype=object)
        X_test = np.array([[True], ["x"]], dtype=object)

        with pytest.raises(ValueError, match=r"unseen: \['x'\]"):
            Gower(_config(self.binary_type)).fit(X_train).transform(X_test)
        with pytest.raises(ValueError, match=f"declare both in {self.binary_type}"):
            Gower(_config(self.binary_type)).fit(X_test)
        with pytest.raises(ValueError, match="more than 2 unique values"):
            Gower(_config(self.binary_type)).fit(np.vstack([X_train, X_test]))
        day = pd.Timestamp("2020-01-01").to_pydatetime()
        X_test = np.array([[day], [day.date()]], dtype=object)
        with pytest.raises(ValueError, match="has 4 unique values total"):
            Gower(_config(self.binary_type)).fit(X_train).transform(X_test)

    def test_invalid_strategy_raises_validation_error(self) -> None:
        """Invalid strategy string raises pydantic ValidationError."""
        with pytest.raises(
            ValidationError,
            match=r"Input should be 'warning', 'error' or 'missing'",
        ):
            _config(self.binary_type, "invalid")

    @SYMMETRIC_ONLY
    def test_strategy_with_pandas_dataframe(self) -> None:
        """Strategy works with pandas DataFrame input."""
        X_train = pd.DataFrame({"col": ["A", "A"]})
        X_test = pd.DataFrame({"col": ["B"]})

        cfg = _config(
            self.binary_type,
            "missing",
            feature_types={"col": self.binary_type},
        )
        gower = Gower(cfg).fit(X_train)

        result = gower.transform(X_test)
        assert np.isnan(result.to_numpy()[0, 0])  # type: ignore[union-attr]

    def test_strategy_with_multiple_unseen_values(self) -> None:
        """Every value outside the coding is missing, however many there are."""
        X_train = np.array([[0], [0], [0]], dtype=object)
        X_test = np.array([[1], [2], [3]], dtype=object)

        gower = Gower(_config(self.binary_type, "warning")).fit(X_train)

        with pytest.warns(UserWarning, match="first unseen") as record:
            assert np.isnan(gower.transform(X_test)[1:]).all()
        assert [w.filename for w in record] == [__file__]
        first = 2 if self.binary_type == "binary_asymmetric" else 1
        assert f"Value {first} " in str(record[0].message)

    def test_matrix_reports_the_first_unseen_value_per_input(self) -> None:
        train = np.array([[0.0], [1.0]])
        first = np.nextafter(1.0, 2.0)
        rows = np.array([[first], [8.0]])
        cfg = _config(self.binary_type, "warning", data_type=np.float64)
        gower = Gower(cfg).fit(train)
        with pytest.warns(UserWarning, match="first unseen") as seen:
            result = calculate_matrix(gower, rows, Y=rows[::-1].copy())
        assert np.isnan(result).all()
        assert len(seen) == 2
        assert f"Unseen value {first} " in str(seen[0].message)
        assert "Unseen value 8 " in str(seen[1].message)
        assert "Valid codes: [0, 1]" in str(seen[0].message)
