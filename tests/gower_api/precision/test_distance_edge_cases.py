# Copyright (c) 2027 the gower-metric developers
# SPDX-License-Identifier: MIT

"""Tests for distance component edge cases — ordinal metadata, ratio zero range, podani."""

import warnings

import numpy as np
import pandas as pd
import pytest

from gower_metric import Config, Gower
from gower_metric.core.config import UnseenStrategy
from tests.gower_api.precision.base import BaseTest


class TestCategoricalOrdinalEdgeCases(BaseTest):
    def test_podani_two_levels(self) -> None:
        """With only two levels, any two different values are 1 apart."""
        data = np.array(
            [
                [1.0, "a"],
                [2.0, "a"],
                [3.0, "a"],
                [4.0, "b"],
            ],
            dtype=object,
        )
        cfg = Config(
            feature_types={0: "numeric", 1: "categorical_ordinal"},
            categorical_ordinal_values_order={1: ["a", "b"]},
            categorical_ordinal_calculation_type="podani",
            data_type=self.dtype,
        )
        gower = Gower(cfg).fit(data)

        assert gower(data[2], data[3]) == pytest.approx((1 / 3 + 1) / 2, rel=1e-3)

    def test_podani_two_levels_pandas(self) -> None:
        """Same test with pandas DataFrame."""
        data = pd.DataFrame(
            {
                "value": [1.0, 2.0, 3.0, 4.0],
                "grade": ["a", "a", "a", "b"],
            },
        )
        cfg = Config(
            feature_types={"value": "numeric", "grade": "categorical_ordinal"},
            categorical_ordinal_values_order={"grade": ["a", "b"]},
            categorical_ordinal_calculation_type="podani",
            data_type=self.dtype,
        )
        gower = Gower(cfg).fit(data)

        dist = gower(data.iloc[2], data.iloc[3])
        assert dist == pytest.approx((1 / 3 + 1) / 2, rel=1e-3)

    def test_kaufman_zero_denom_returns_zero_dist(self) -> None:
        """All ordinal values the same → denom=0 → dist=0."""
        data = np.array(
            [
                [1.0, "a"],
                [2.0, "a"],
            ],
            dtype=object,
        )
        cfg = Config(
            feature_types={0: "numeric", 1: "categorical_ordinal"},
            categorical_ordinal_values_order={1: ["a"]},
            data_type=self.dtype,
        )
        with pytest.warns(UserWarning, match="constant in the fitted data"):
            gower = Gower(cfg).fit(data)
        dist = gower(data[0], data[1])
        assert 0.0 <= self.dtype(dist) <= 1.0

    def test_kaufman_zero_denom_pandas(self) -> None:
        data = pd.DataFrame({"val": [1.0, 2.0], "grade": ["a", "a"]})
        cfg = Config(
            feature_types={"val": "numeric", "grade": "categorical_ordinal"},
            categorical_ordinal_values_order={"grade": ["a"]},
            data_type=self.dtype,
        )
        with pytest.warns(UserWarning, match="constant in the fitted data"):
            gower = Gower(cfg).fit(data)
        dist = gower(data.iloc[0], data.iloc[1])
        assert 0.0 <= self.dtype(dist) <= 1.0


class TestRatioScaleZeroRange(BaseTest):
    def test_zero_range_ratio_produces_zero_diff(self) -> None:
        """Constant ratio column → range=0 → diff should be 0."""
        data = np.array(
            [
                [5.0, "A"],
                [5.0, "B"],
                [5.0, "A"],
            ],
            dtype=object,
        )
        cfg = Config(
            feature_types={0: "ratio_scale_interval", 1: "categorical_nominal"},
            data_type=self.dtype,
        )
        with pytest.warns(UserWarning, match="constant in the fitted data"):
            gower = Gower(cfg).fit(data)
        dist = gower(data[0], data[1])
        assert 0.0 <= self.dtype(dist) <= 1.0

    def test_zero_range_ratio_pandas(self) -> None:
        data = pd.DataFrame({"ratio": [5.0, 5.0, 5.0], "cat": ["A", "B", "A"]})
        cfg = Config(
            feature_types={
                "ratio": "ratio_scale_interval",
                "cat": "categorical_nominal",
            },
            data_type=self.dtype,
        )
        with pytest.warns(UserWarning, match="constant in the fitted data"):
            gower = Gower(cfg).fit(data)
        dist = gower(data.iloc[0], data.iloc[1])
        assert 0.0 <= self.dtype(dist) <= 1.0


class TestMissingStrategyIntegration(BaseTest):
    def test_max_dist_strategy(self) -> None:
        data = np.array(
            [
                [1.0, "A"],
                [2.0, "B"],
                [np.nan, "A"],
            ],
            dtype=object,
        )
        cfg = Config(
            feature_types={0: "numeric", 1: "categorical_nominal"},
            missing_strategy="max_dist",
            data_type=self.dtype,
        )
        gower = Gower(cfg).fit(data)
        dist = gower(data[0], data[2])
        assert self.dtype(dist) > 0

    def test_max_dist_strategy_pandas(self) -> None:
        data = pd.DataFrame({"val": [1.0, 2.0, np.nan], "cat": ["A", "B", "A"]})
        cfg = Config(
            feature_types={"val": "numeric", "cat": "categorical_nominal"},
            missing_strategy="max_dist",
            data_type=self.dtype,
        )
        gower = Gower(cfg).fit(data)
        dist = gower(data.iloc[0], data.iloc[2])
        assert self.dtype(dist) > 0

    def test_raise_error_strategy(self) -> None:
        data = np.array(
            [
                [1.0, "A"],
                [2.0, "B"],
            ],
            dtype=object,
        )
        cfg = Config(
            feature_types={0: "numeric", 1: "categorical_nominal"},
            missing_strategy="raise_error",
            data_type=self.dtype,
        )
        gower = Gower(cfg).fit(data)
        dist = gower(data[0], data[1])
        assert 0.0 <= self.dtype(dist) <= 1.0


class TestMaxDistBounded(BaseTest):
    """Max_dist strategy must produce distances in [0, 1]."""

    def test_max_dist_single_missing_feature(self) -> None:
        data = np.array(
            [[1.0, "A"], [2.0, np.nan]],
            dtype=object,
        )
        cfg = Config(
            feature_types={0: "numeric", 1: "categorical_nominal"},
            missing_strategy="max_dist",
            data_type=self.dtype,
        )
        gower = Gower(cfg).fit(data)
        dist = gower(data[0], data[1])
        assert 0.0 <= self.dtype(dist) <= 1.0

    def test_max_dist_all_missing_one_side(self) -> None:
        data = np.array(
            [[1.0, "A", 10.0], [np.nan, np.nan, np.nan]],
            dtype=object,
        )
        cfg = Config(
            feature_types={0: "numeric", 1: "categorical_nominal", 2: "numeric"},
            missing_strategy="max_dist",
            data_type=self.dtype,
        )
        with pytest.warns(UserWarning, match="constant in the fitted data"):
            gower = Gower(cfg).fit(data)
        dist = gower(data[0], data[1])
        assert 0.0 <= self.dtype(dist) <= 1.0
        assert dist == pytest.approx(1.0, rel=1e-6)

    def test_max_dist_partial_missing_bounded(self) -> None:
        """Multiple features, some present with nonzero dist, some missing.

        Previously, the denominator excluded missing pairs, making dist > 1.0.
        """
        data = np.array(
            [[0.0, "A", 5.0], [10.0, np.nan, np.nan]],
            dtype=object,
        )
        cfg = Config(
            feature_types={0: "numeric", 1: "categorical_nominal", 2: "numeric"},
            missing_strategy="max_dist",
            data_type=self.dtype,
        )
        with pytest.warns(UserWarning, match="constant in the fitted data"):
            gower = Gower(cfg).fit(data)
        dist = gower(data[0], data[1])
        assert 0.0 <= self.dtype(dist) <= 1.0


class TestRaiseErrorMessage(BaseTest):
    """Raise_error strategy provides descriptive error message."""

    def test_raise_error_message_content(self) -> None:
        data = np.array(
            [[1.0, "A"], [2.0, "A"], [np.nan, "B"]],
            dtype=object,
        )
        cfg = Config(
            feature_types={0: "numeric", 1: "categorical_nominal"},
            missing_strategy="raise_error",
            data_type=self.dtype,
        )
        gower = Gower(cfg).fit(data)
        with pytest.raises(
            ValueError,
            match=r"Missing values detected after encoding at b\[0\] \(zero-based\)",
        ):
            gower(data[0], data[2])

    @pytest.mark.parametrize(
        ("strategy", "value", "expected"),
        [
            ("missing", 0, r"after encoding at b\[2\]"),
            ("missing", np.nan, r"after encoding at a\[1\]"),
            ("warning", 0, r"after encoding at b\[2\]"),
            ("error", np.nan, "Unseen value 2 .*column 2"),
        ],
    )
    def test_unseen_in_second_record(
        self,
        strategy: UnseenStrategy,
        value: float,
        expected: str,
    ) -> None:
        cfg = Config(
            feature_types={0: "numeric", 1: "numeric", 2: "categorical_nominal"},
            handle_unseen_categorical_nominal=strategy,
            missing_strategy="raise_error",
            data_type=self.dtype,
        )
        gower = Gower(cfg).fit([[0, 0, 0], [1, 1, 1]])
        a = np.array([0, value, 0], dtype=self.dtype)
        b = np.array([1, 1, 2], dtype=self.dtype)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with pytest.raises(ValueError, match=expected):
                gower(a, b)
        if strategy == "warning":
            assert [w.filename for w in caught] == [__file__]
            assert caught[0].category is UserWarning
            assert "Unseen value 2" in str(caught[0].message)
        else:
            assert not caught


class TestPodaniNaN(BaseTest):
    """Podani calculation with NaN should not produce RuntimeWarning."""

    def test_podani_with_missing_no_warning(self) -> None:
        data = np.array(
            [["low", "A"], ["high", "B"], [np.nan, "A"]],
            dtype=object,
        )
        cfg = Config(
            feature_types={0: "categorical_ordinal", 1: "categorical_nominal"},
            categorical_ordinal_values_order={0: ["low", "medium", "high"]},
            categorical_ordinal_calculation_type="podani",
            data_type=self.dtype,
        )
        gower = Gower(cfg).fit(data)

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            dist = gower(data[0], data[2])
            runtime_warnings = [x for x in w if issubclass(x.category, RuntimeWarning)]
            assert len(runtime_warnings) == 0, (
                f"Unexpected RuntimeWarning(s): {[str(x.message) for x in runtime_warnings]}"
            )

        assert dist == pytest.approx(0.0)


def test_constant_feature_error_only_describes_declared_columns() -> None:
    data = pd.DataFrame({"a": [1, 1], "b": [1, 2]})
    gower = Gower(Config(feature_types={0: "numeric"}))
    with pytest.raises(
        ValueError,
        match=r"Every declared feature is constant.*nothing to compare: 'a'$",
    ):
        gower.fit(data)


class TestPodaniConstantVariable(BaseTest):
    """Podani does not allow variables with constant values."""

    def test_podani_constant_variable_is_refused(self) -> None:
        """A single constant variable leaves nothing to compare."""
        data = np.array(
            [["low"], ["low"]],
            dtype=object,
        )
        cfg = Config(
            feature_types={0: "categorical_ordinal"},
            categorical_ordinal_values_order={0: ["low"]},
            categorical_ordinal_calculation_type="podani",
            data_type=self.dtype,
        )
        with pytest.raises(ValueError, match="Every declared feature is constant"):
            Gower(cfg).fit(data)
