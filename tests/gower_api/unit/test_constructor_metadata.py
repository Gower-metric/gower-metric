# Copyright (c) 2025 - 2026 the gower-metric developers
# SPDX-License-Identifier: MIT

from functools import cached_property
from typing import Any

import numpy as np
import pandas as pd
import pytest

from gower_metric import Config, Gower

DEFAULT_DTYPE = np.float64


def test_model_checks_changes_made_to_the_config() -> None:
    class Extended(Config, extra="allow"):
        tag: str = "extra"

        @cached_property
        def count(self) -> int:
            return len(self.feature_types)

    config = Extended.model_validate({"feature_types": {0: "numeric"}, "label": "age"})
    assert config.count == 1
    Gower(config)
    with pytest.raises(ValueError, match="typo"):
        Gower(Config(feature_types={0: "numeric"}).model_copy(update={"typo": 1}))
    config.discretization = "silvermann"  # type: ignore[assignment]
    with pytest.raises(ValueError, match="discretization"):
        Gower(config)


def test_models_of_one_config_share_no_setting() -> None:
    """A change in the settings of one model stays there."""
    config = Config(
        feature_types={
            0: "categorical_ordinal",
            1: "binary_symmetric",
            2: "binary_asymmetric",
        },
        feature_weights={0: 1.0},
        categorical_ordinal_values_order={0: ["a", "b"]},
        binary_symmetric_value_order={1: ["n", "y"]},
        binary_asymmetric_value_order={2: ["n", "y"]},
    )
    before = config.model_copy(deep=True)
    gower: Any = Gower(config)
    gower.feature_weights[0] = 9.0
    gower.categorical_ordinal_values_order[0].reverse()
    gower.binary_symmetric_value_order[0] = [0, 1]
    gower.binary_asymmetric_value_order[2].reverse()
    assert config == before


class TestBinaryAbMapping:
    @pytest.mark.parametrize("bin_type", ["binary_symmetric", "binary_asymmetric"])
    def test_binary_ab_mapping(self, bin_type: str) -> None:
        """Test that arbitrary binary values (e.g., 'A', 'B') are correctly mapped."""
        data = pd.DataFrame(
            {
                "feature1": ["A", "B", "A", "B"],
                "feature2": ["A", "A", "B", "B"],
            },
        )
        feature_types: dict[int | str, str] = {
            "feature1": bin_type,
            "feature2": bin_type,
        }

        extra: dict[str, object] = {}
        if bin_type == "binary_asymmetric":
            extra["binary_asymmetric_value_order"] = {
                "feature1": ["A", "B"],
                "feature2": ["A", "B"],
            }
        cfg = Config(feature_types=feature_types, data_type=DEFAULT_DTYPE, **extra)  # type: ignore[arg-type]
        gower = Gower(cfg)

        gower.fit(data)
        transformed = gower.transform(data)

        # features are sorted alphabetically, so A -> 0.0 and B -> 1.0

        res1 = transformed["feature1"].to_numpy()  # type: ignore[call-overload]
        np.testing.assert_array_equal(res1, [0.0, 1.0, 0.0, 1.0])
        res2 = transformed["feature2"].to_numpy()  # type: ignore[call-overload]
        np.testing.assert_array_equal(res2, [0.0, 0.0, 1.0, 1.0])


class TestOrdinalConsistency:
    def test_ordinal_consistency(self) -> None:
        """Test consistency of ordinal features in train/test split.

        Order is defined in config: ['low', 'medium', 'high'].
        Fit on ['low', 'medium'].
        Transform on ['high'] -> should be NaN (declared, but absent at fit).
        Transform on ['extra'] -> should be NaN (unseen/invalid).
        """
        X_train = pd.DataFrame({"ord": ["low", "medium"]})
        X_test = pd.DataFrame({"ord": ["high", "extra"]})

        cfg = Config(
            feature_types={"ord": "categorical_ordinal"},
            categorical_ordinal_values_order={"ord": ["low", "medium", "high"]},
            handle_unseen_categorical_ordinal="missing",
            data_type=DEFAULT_DTYPE,
        )
        gower = Gower(cfg)
        gower.fit(X_train)

        t_train = gower.transform(X_train)
        res_train = t_train["ord"].to_numpy()  # type: ignore[call-overload]

        np.testing.assert_array_equal(res_train, [0.0, 1.0])

        t_test = gower.transform(X_test)
        res_test = t_test["ord"].to_numpy()  # type: ignore[call-overload]

        np.testing.assert_array_equal(res_test, [np.nan, np.nan])


class TestBinaryTooManyValues:
    @pytest.mark.parametrize("bin_type", ["binary_symmetric", "binary_asymmetric"])
    def test_binary_too_many_values(self, bin_type: str) -> None:
        """Test that fit raises ValueError if a binary column has > 2 unique values."""
        data = pd.DataFrame(
            {
                "feature1": ["A", "B", "C", "A"],
            },
        )
        feature_types: dict[int | str, str] = {
            "feature1": bin_type,
        }
        cfg = Config(feature_types=feature_types, data_type=DEFAULT_DTYPE)
        gower = Gower(cfg)

        with pytest.raises(ValueError, match="more than 2 unique values"):
            gower.fit(data)


class TestBinaryUnseenValueDegenerateFit:
    def test_binary_unseen_value_degenerate_fit(self) -> None:
        """Test that transform maps to NaN if fit saw only 1 value (degenerate).

        Symmetric only: an asymmetric mapping always holds both values, declared
        or 0/1 (Gower 1971, Table 2), so a value it lacks is a third value.
        """
        data_fit = pd.DataFrame({"feature1": ["A"]})
        data_transform = pd.DataFrame({"feature1": ["B"]})

        cfg = Config(
            feature_types={"feature1": "binary_symmetric"},
            handle_unseen_binary_symmetric="missing",
            data_type=DEFAULT_DTYPE,
        )

        gower = Gower(cfg)
        gower.fit(data_fit)

        transformed = gower.transform(data_transform)

        # 'A' -> {A: 0.0}. 'B' is unseen, maps to NaN
        expected = np.array([np.nan])

        res = transformed["feature1"].to_numpy()  # type: ignore[call-overload]

        np.testing.assert_array_equal(res, expected)


class TestBinaryUnseenValueCompleteFit:
    @pytest.mark.parametrize("bin_type", ["binary_symmetric", "binary_asymmetric"])
    def test_binary_unseen_value_complete_fit(self, bin_type: str) -> None:
        """Test that transform raises ValueError if fit saw 2 values (complete)."""
        data_fit = pd.DataFrame({"feature1": [0, 1]})
        data_transform = pd.DataFrame({"feature1": [2]})

        if bin_type == "binary_asymmetric":
            cfg = Config(
                feature_types={"feature1": bin_type},
                handle_unseen_binary_asymmetric="error",
                data_type=DEFAULT_DTYPE,
            )
        else:
            cfg = Config(
                feature_types={"feature1": bin_type},
                handle_unseen_binary_symmetric="error",
                data_type=DEFAULT_DTYPE,
            )

        gower = Gower(cfg)
        gower.fit(data_fit)

        with pytest.raises(ValueError, match=r"has 3 unique values total"):
            gower.transform(data_transform)
