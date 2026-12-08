# Copyright (c) 2025 - 2026 the gower-metric developers
# SPDX-License-Identifier: MIT

"""Tests for unique transform branches — NaN passthrough, degenerate columns, dtype variants."""

import itertools
import warnings
from typing import Any, ClassVar, Literal

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest

from gower_metric import Config, Gower
from gower_metric.utils.matrix.distance import calculate_matrix
from tests.conftest import NUMPY_NUMERIC_TYPES

BINARY_TYPES = ["binary_asymmetric", "binary_symmetric"]
CATEGORICAL_TYPES = ["categorical_nominal", "categorical_ordinal"]


def _binary_config(
    binary_type: str,
    feature_types: dict[int | str, str],
    **extra: Any,
) -> Config:
    """Build a Config for a binary + numeric column pair."""
    kw: dict[str, Any] = {
        "feature_types": feature_types,
        f"handle_unseen_{binary_type}": "missing",
        "out_of_range": "clip",
    }
    kw.update(extra)
    return Config(**kw)


def _categorical_config(cat_type: str, **extra: Any) -> Config:
    """Build a Config for a single categorical + numeric column."""
    kw: dict[str, Any] = {
        "feature_types": {0: cat_type, 1: "numeric"},
        f"handle_unseen_{cat_type}": "warning",
        "out_of_range": "clip",
    }
    if cat_type == "categorical_ordinal":
        kw["categorical_ordinal_values_order"] = extra.pop(
            "values_order",
            {0: ["low", "medium", "high"]},
        )
    kw.update(extra)
    return Config(**kw)


def _categorical_config_pandas(cat_type: str) -> Config:
    """Build a Config for a pandas categorical + numeric column pair."""
    kw: dict[str, Any] = {
        "feature_types": {"cat": cat_type, "val": "numeric"},
        f"handle_unseen_{cat_type}": "warning",
        "out_of_range": "clip",
    }
    if cat_type == "categorical_ordinal":
        kw["categorical_ordinal_values_order"] = {"cat": ["low", "medium", "high"]}
    return Config(**kw)


class TestBinaryNaNPassthrough:
    """NaN values in binary columns pass through as NaN."""

    @pytest.fixture(autouse=True, params=BINARY_TYPES)
    def setup_binary_type(self, request: pytest.FixtureRequest) -> None:
        self.binary_type: str = request.param

    def test_nan_passthrough_numpy(self) -> None:
        train = np.array([[0, 1.0], [1, 2.0]], dtype=object)
        test = np.array([[np.nan, 3.0]], dtype=object)
        cfg = _binary_config(self.binary_type, {0: self.binary_type, 1: "numeric"})
        result = Gower(cfg).fit(train).transform(test)
        assert np.isnan(float(result[0][0]))

    def test_nan_passthrough_pandas(self) -> None:
        train = pd.DataFrame({"flag": [0, 1], "val": [1.0, 2.0]})
        test = pd.DataFrame({"flag": [np.nan], "val": [3.0]})
        cfg = _binary_config(
            self.binary_type,
            {"flag": self.binary_type, "val": "numeric"},
        )
        result = Gower(cfg).fit(train).transform(test)
        assert isinstance(result, pd.DataFrame)
        assert np.isnan(result.to_numpy()[0, 0])


class TestDegenerateBinaryColumn:
    """Binary column with all NaN values should still fit."""

    @pytest.fixture(autouse=True, params=BINARY_TYPES)
    def setup_binary_type(self, request: pytest.FixtureRequest) -> None:
        self.binary_type: str = request.param

    def test_all_nan_fit_numpy(self) -> None:
        train = np.array([[np.nan, 1.0], [np.nan, 2.0]], dtype=object)
        cfg = _binary_config(self.binary_type, {0: self.binary_type, 1: "numeric"})
        result = Gower(cfg).fit(train).transform(train)
        assert result.shape == (2, 2)

    def test_all_nan_fit_pandas(self) -> None:
        train = pd.DataFrame({"flag": [np.nan, np.nan], "val": [1.0, 2.0]})
        cfg = _binary_config(
            self.binary_type,
            {"flag": self.binary_type, "val": "numeric"},
        )
        result = Gower(cfg).fit(train).transform(train)
        assert result.shape == (2, 2)


class TestColumnWithNoObservedValue:
    """A column of only missing values is excluded, and the warning says why."""

    KINDS: ClassVar[list[str]] = [
        *BINARY_TYPES,
        *CATEGORICAL_TYPES,
        "numeric",
        "ratio_scale_interval",
    ]

    @staticmethod
    def _config(kind: str, **extra: Any) -> Config:
        if kind == "categorical_ordinal":
            extra["categorical_ordinal_values_order"] = {"e": ["lo", "hi"]}
        return Config(feature_types={"x": "numeric", "e": kind}, **extra)

    @pytest.mark.parametrize("kind", KINDS)
    def test_is_excluded_as_empty_not_constant(self, kind: str) -> None:
        train = pd.DataFrame(
            {"x": [0.0, 1.0, 3.0], "e": pd.Series([np.nan] * 3, dtype=object)},
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            gower = Gower(self._config(kind)).fit(train)
        messages = [str(w.message) for w in caught]
        assert gower.excluded_features == [1]
        assert any("no observed value" in m and "'e'" in m for m in messages)
        assert not any("constant" in m for m in messages)

    @pytest.mark.parametrize("kind", KINDS)
    def test_counts_for_nothing_under_max_dist(self, kind: str) -> None:
        alone = pd.DataFrame({"x": [0.0, 1.0, 3.0]})
        train = alone.assign(e=pd.Series([np.nan] * 3, dtype=object))
        with pytest.warns(UserWarning, match="no observed value"):
            gower = Gower(self._config(kind, missing_strategy="max_dist")).fit(train)
        without = Gower(
            Config(feature_types={"x": "numeric"}, missing_strategy="max_dist"),
        ).fit(alone)
        np.testing.assert_array_equal(
            calculate_matrix(gower, train),
            calculate_matrix(without, alone),
        )

    def test_alone_it_leaves_nothing_to_compare(self) -> None:
        train = pd.DataFrame({"e": pd.Series([np.nan] * 3, dtype=object)})
        cfg = Config(feature_types={"e": "categorical_nominal"})
        with pytest.raises(ValueError, match="no observed value"):
            Gower(cfg).fit(train)


class TestCategoricalNaNTransform:
    """NaN in categorical columns produces NaN output."""

    @pytest.fixture(autouse=True, params=CATEGORICAL_TYPES)
    def setup_cat_type(self, request: pytest.FixtureRequest) -> None:
        self.cat_type: str = request.param

    def _train_data(self) -> npt.NDArray[np.generic]:
        if self.cat_type == "categorical_ordinal":
            return np.array([["low", 1.0], ["high", 2.0]], dtype=object)
        return np.array([["A", 1.0], ["B", 2.0]], dtype=object)

    def test_nan_transform_produces_nan(self) -> None:
        test = np.array([[np.nan, 3.0]], dtype=object)
        cfg = _categorical_config(self.cat_type)
        result = Gower(cfg).fit(self._train_data()).transform(test)
        assert np.isnan(float(result[0][0]))

    def test_no_unseen_warning_not_triggered(self) -> None:
        """Warning strategy configured but all values seen — no warning fired."""
        train = self._train_data()
        extra = (
            {"values_order": {0: ["low", "high"]}}
            if self.cat_type == "categorical_ordinal"
            else {}
        )
        cfg = _categorical_config(self.cat_type, **extra)
        result = Gower(cfg).fit(train).transform(train)
        assert not np.isnan(float(result[0][0]))

    def test_nan_transform_pandas(self) -> None:
        train = (
            pd.DataFrame({"cat": ["low", "high"], "val": [1.0, 2.0]})
            if self.cat_type == "categorical_ordinal"
            else pd.DataFrame({"cat": ["A", "B"], "val": [1.0, 2.0]})
        )
        test = pd.DataFrame({"cat": [np.nan], "val": [3.0]})
        cfg = _categorical_config_pandas(self.cat_type)
        result = Gower(cfg).fit(train).transform(test)
        assert isinstance(result, pd.DataFrame)
        assert np.isnan(result.to_numpy()[0, 0])


class TestTransformDtypeVariants:
    """Transform output dtype matches configured data_type."""

    @pytest.fixture(autouse=True, params=[np.float32, np.float64])
    def setup_dtype(self, request: pytest.FixtureRequest) -> None:
        self.dtype = request.param

    def test_output_dtype_numpy(self) -> None:
        train = np.array([["A", 1.0], ["B", 2.0]], dtype=object)
        cfg = Config(
            feature_types={0: "categorical_nominal", 1: "numeric"},
            data_type=self.dtype,
        )
        result = Gower(cfg).fit(train).transform(train)
        assert result.dtype == self.dtype

    def test_output_dtype_pandas(self) -> None:
        train = pd.DataFrame({"cat": ["A", "B"], "val": [1.0, 2.0]})
        cfg = Config(
            feature_types={"cat": "categorical_nominal", "val": "numeric"},
            data_type=self.dtype,
        )
        result = Gower(cfg).fit(train).transform(train)
        assert isinstance(result, pd.DataFrame)
        assert (result.dtypes == self.dtype).all()


class TestEncodedTableInAnotherFloatType:
    """Encoded data with missing values gives the same result in any float type."""

    @pytest.mark.parametrize("unseen", ["error", "missing"])
    @pytest.mark.parametrize(
        ("data_type", "copy_type"),
        list(itertools.permutations(NUMPY_NUMERIC_TYPES, 2)),
        ids=lambda t: t.__name__,
    )
    def test_is_not_encoded_again(
        self,
        data_type: type[np.floating],
        copy_type: type[np.floating],
        unseen: Literal["error", "missing"],
    ) -> None:
        df = pd.DataFrame(
            {
                "x": [0.0, 1.0, 3.0, 4.0],
                "c": pd.Series(["a", None, "b", "a"], dtype=object),
                "b": pd.Series([1.0, 0.0, np.nan, 1.0], dtype=object),
            },
        )
        cfg = Config(
            feature_types={
                "x": "numeric",
                "c": "categorical_nominal",
                "b": "binary_symmetric",
            },
            data_type=data_type,
            handle_unseen_categorical_nominal=unseen,
        )
        gower = Gower(cfg).fit(df)
        encoded = np.asarray(gower.transform(df))
        copy = encoded.astype(copy_type)

        np.testing.assert_array_equal(
            calculate_matrix(gower, copy),
            calculate_matrix(gower, encoded),
        )
        np.testing.assert_array_equal(
            calculate_matrix(gower, copy, Y=copy),
            calculate_matrix(gower, encoded, Y=encoded),
        )
        np.testing.assert_array_equal(
            [[gower(a, b) for b in copy] for a in copy],
            [[gower(a, b) for b in encoded] for a in encoded],
        )
