# Copyright (c) 2025 - 2026 the gower-metric developers
# SPDX-License-Identifier: MIT

"""Tests for Config field validators."""

from enum import Enum

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from gower_metric import Config, Gower
from gower_metric.core.config import OutOfRangeStrategy
from gower_metric.utils.discretization_types import knn, silverman

DEFAULT_DTYPE = np.float64


def test_explicit_defaults_round_trip() -> None:
    cfg = Config(feature_types={0: "numeric"}, k_neighbors=None)
    assert Config(**cfg.model_dump()) == cfg


def test_abstract_float_type_raises() -> None:
    class Abstract(np.floating):
        pass

    for dtype in (np.floating, Abstract):
        with pytest.raises(ValidationError, match="data_type"):
            Config(feature_types={0: "numeric"}, data_type=dtype)


class TestFeatureTypeValidation:
    def test_enum_column_names(self) -> None:
        Column = Enum("Column", {"AGE": "age", "CODE": "0"}, type=str)

        data = pd.DataFrame([[0, 1], [1, 0]], columns=list(Column))
        cfg = Config(
            feature_types=dict.fromkeys(Column, "numeric"),
            feature_weights={Column.CODE: 3},
        )
        model = Gower(cfg).fit(data)
        np.testing.assert_array_equal(model.weights, [1, 3])
        np.testing.assert_array_equal(model.fit(data.to_numpy()).weights, [1, 3])

    def test_invalid_feature_type_raises(self) -> None:
        with pytest.raises(ValidationError, match="Invalid feature type") as error:
            Config(
                feature_types={0: "unknown_type", 1: "binary_symmetric"},
                binary_symmetric_value_order={1: [0, 1]},
                conditional_distances=True,
            )
        assert error.value.error_count() == 1

    def test_valid_feature_types_pass(self) -> None:
        cfg = Config(feature_types={0: "numeric"}, data_type=DEFAULT_DTYPE)
        assert cfg.feature_types[0] == "numeric"


class TestFeatureWeightsValidation:
    @pytest.mark.parametrize("weight", [-1.0, float("nan"), float("inf")])
    def test_negative_or_non_finite_weight_raises(self, weight: float) -> None:
        with pytest.raises(ValidationError, match="finite and non-negative"):
            Config(
                feature_types={0: "numeric", 1: "numeric"},
                feature_weights={0: 1.0, 1: weight},
            )


class TestKNeighborsValidation:
    def test_zero_raises(self) -> None:
        with pytest.raises(ValidationError):
            Config(feature_types={0: "numeric"}, k_neighbors=0, data_type=DEFAULT_DTYPE)

    def test_negative_raises(self) -> None:
        with pytest.raises(ValidationError):
            Config(
                feature_types={0: "numeric"},
                k_neighbors=-5,
                data_type=DEFAULT_DTYPE,
            )


class TestOrdinalOrderValidation:
    def test_missing_order_for_ordinal_column_raises(self) -> None:
        with pytest.raises(ValidationError, match="must have a values order defined"):
            Config(
                feature_types={0: "categorical_ordinal"},
                categorical_ordinal_values_order=None,
                data_type=DEFAULT_DTYPE,
            )

    def test_partial_order_missing_column_raises(self) -> None:
        with pytest.raises(ValidationError, match="Missing order definitions"):
            Config(
                feature_types={0: "categorical_ordinal", 1: "categorical_ordinal"},
                categorical_ordinal_values_order={0: ["a", "b"]},
                data_type=DEFAULT_DTYPE,
            )

    def test_order_for_another_column_raises(self) -> None:
        with pytest.raises(ValidationError, match="non-categorical_ordinal columns"):
            Config(
                feature_types={0: "numeric"},
                categorical_ordinal_values_order={0: ["a", "b"]},
            )


class TestHandleUnseenValidation:
    """Pydantic Literal type checks catch invalid values before our validators run.

    We test that the right error is raised regardless of whether it's Pydantic or our code.
    """

    def test_invalid_handle_unseen_binary_asymmetric(self) -> None:
        with pytest.raises(ValidationError):
            Config(
                feature_types={0: "binary_asymmetric"},
                handle_unseen_binary_asymmetric="bad",  # type: ignore[arg-type]
                data_type=DEFAULT_DTYPE,
            )

    def test_invalid_handle_unseen_binary_symmetric(self) -> None:
        with pytest.raises(ValidationError):
            Config(
                feature_types={0: "binary_symmetric"},
                handle_unseen_binary_symmetric="bad",  # type: ignore[arg-type]
                data_type=DEFAULT_DTYPE,
            )

    def test_invalid_handle_unseen_categorical_nominal(self) -> None:
        with pytest.raises(ValidationError):
            Config(
                feature_types={0: "categorical_nominal"},
                handle_unseen_categorical_nominal="bad",  # type: ignore[arg-type]
                data_type=DEFAULT_DTYPE,
            )

    def test_invalid_handle_unseen_categorical_ordinal(self) -> None:
        with pytest.raises(ValidationError):
            Config(
                feature_types={0: "categorical_ordinal"},
                categorical_ordinal_values_order={0: ["a", "b"]},
                handle_unseen_categorical_ordinal="bad",  # type: ignore[arg-type]
                data_type=DEFAULT_DTYPE,
            )


class TestBinaryValueOrderValidation:
    @pytest.mark.parametrize("kind", ["binary_symmetric", "binary_asymmetric"])
    @pytest.mark.parametrize("order", [[0], [0, 1, 2], [0, 0], [0, np.nan]])
    def test_refit_checks_binary_order(self, kind: str, order: list[object]) -> None:
        X = np.array([[0, 1], [0, 2]])
        gower = Gower(Config(feature_types={0: kind, 1: "numeric"})).fit(X)
        setattr(gower, f"{kind}_value_order", {0: order})
        with pytest.raises(ValueError, match=kind):
            gower.fit(X)

    @pytest.mark.parametrize("kind", ["binary_symmetric", "binary_asymmetric"])
    @pytest.mark.parametrize("column", [1, 2])
    def test_refit_checks_binary_column(self, kind: str, column: int) -> None:
        X = np.array([[0, 1], [1, 2]])
        gower = Gower(Config(feature_types={0: kind, 1: "numeric"})).fit(X)
        setattr(gower, f"{kind}_value_order", {column: [0, 1]})
        with pytest.raises(ValueError, match=kind):
            gower.fit(X)

    def test_asymmetric_wrong_count_raises(self) -> None:
        with pytest.raises(ValidationError, match="exactly 2 values"):
            Config(
                feature_types={0: "binary_asymmetric"},
                binary_asymmetric_value_order={0: [0, 1, 2]},
                data_type=DEFAULT_DTYPE,
            )

    def test_asymmetric_duplicate_values_raises(self) -> None:
        with pytest.raises(ValidationError, match="must be unique"):
            Config(
                feature_types={0: "binary_asymmetric"},
                binary_asymmetric_value_order={0: [1, 1]},
                data_type=DEFAULT_DTYPE,
            )

    def test_asymmetric_extra_column_raises(self) -> None:
        with pytest.raises(ValidationError, match="binary_asymmetric.*feature_types"):
            Config(
                feature_types={0: "binary_asymmetric"},
                binary_asymmetric_value_order={0: [0, 1], 1: [0, 1]},
                data_type=DEFAULT_DTYPE,
            )

    def test_symmetric_wrong_count_raises(self) -> None:
        with pytest.raises(ValidationError, match="exactly 2 values"):
            Config(
                feature_types={0: "binary_symmetric"},
                binary_symmetric_value_order={0: [0, 1, 2]},
                data_type=DEFAULT_DTYPE,
            )

    def test_symmetric_duplicate_values_raises(self) -> None:
        with pytest.raises(ValidationError, match="must be unique"):
            Config(
                feature_types={0: "binary_symmetric"},
                binary_symmetric_value_order={0: [1, 1]},
                data_type=DEFAULT_DTYPE,
            )

    def test_symmetric_extra_column_raises(self) -> None:
        with pytest.raises(ValidationError, match="binary_symmetric.*feature_types"):
            Config(
                feature_types={0: "binary_symmetric"},
                binary_symmetric_value_order={0: [0, 1], 1: [0, 1]},
                data_type=DEFAULT_DTYPE,
            )

    def test_binary_order_needs_the_same_key_as_the_type(self) -> None:
        with pytest.raises(ValidationError, match="same key.*feature_types.*'flag'"):
            Config(
                feature_types={"flag": "binary_asymmetric"},
                binary_asymmetric_value_order={0: [0, 1]},
            )


class TestConditionalDistancesValidation:
    def test_threshold_without_conditional_distances_raises(self) -> None:
        with pytest.raises(
            ValidationError,
            match="conditional_distances_threshold_coeff",
        ):
            Config(
                feature_types={0: "numeric"},
                conditional_distances_threshold_coeff=2,
            )

    def test_invalid_conditional_distances_type(self) -> None:
        """Pydantic Literal[True, False] catches non-bool values."""
        with pytest.raises(ValidationError):
            Config(
                feature_types={0: "numeric", 1: "categorical_nominal"},
                conditional_distances=2,  # type: ignore[arg-type]
                data_type=DEFAULT_DTYPE,
            )


class TestOutOfRangeConfigValidation:
    """Config validation for out_of_range parameter."""

    @pytest.mark.parametrize("strategy", ["clip", "warning", "error"])
    def test_valid_values(self, strategy: OutOfRangeStrategy) -> None:
        cfg = Config(feature_types={0: "numeric"}, out_of_range=strategy)
        assert cfg.out_of_range == strategy

    def test_invalid_value_raises(self) -> None:
        with pytest.raises(ValidationError, match=r"Input should be"):
            Config(feature_types={0: "numeric"}, out_of_range="invalid")  # type: ignore[arg-type]

    def test_default_is_error(self) -> None:
        cfg = Config(feature_types={0: "numeric"})
        assert cfg.out_of_range == "error"


class TestSkipOutOfRangeConfigValidation:
    """Config validation for skip_out_of_range_validation parameter."""

    @pytest.mark.parametrize("flag", [True, False])
    def test_valid_values(self, flag: bool) -> None:
        cfg = Config(feature_types={0: "numeric"}, skip_out_of_range_validation=flag)
        assert cfg.skip_out_of_range_validation == flag

    @pytest.mark.parametrize("invalid_value", ["no", "yes", 1, 0])
    def test_invalid_value_raises(self, invalid_value: object) -> None:
        with pytest.raises(ValidationError, match=r"Input should be a valid boolean"):
            Config(
                feature_types={0: "numeric"},
                skip_out_of_range_validation=invalid_value,  # type: ignore[arg-type]
            )

    def test_default_is_false(self) -> None:
        cfg = Config(feature_types={0: "numeric"})
        assert cfg.skip_out_of_range_validation is False


class TestSilvermanConstantConfigValidation:
    """Config validation for silverman_constant parameter."""

    def test_default_no_discretization_passes(self) -> None:
        cfg = Config(feature_types={0: "numeric"})
        assert cfg.silverman_constant == 1.06

    def test_default_with_knn_passes(self) -> None:
        cfg = Config(feature_types={0: "numeric"}, discretization=knn.NAME)
        assert cfg.silverman_constant == 1.06

    @pytest.mark.parametrize("c", [0.9, 1.06, 0.5, 2.0, 1])
    def test_valid_values_with_full_silverman(self, c: float) -> None:
        cfg = Config(
            feature_types={0: "numeric"},
            silverman_constant=c,
            discretization=silverman.NAME,
        )
        assert cfg.silverman_constant == c

    def test_set_silverman_constant_without_discretization_raises(self) -> None:
        with pytest.raises(ValidationError, match="silverman_constant"):
            Config(feature_types={0: "numeric"}, silverman_constant=0.9)

    def test_set_silverman_constant_with_discretization_knn_raises(self) -> None:
        with pytest.raises(ValidationError, match="silverman_constant"):
            Config(
                feature_types={0: "numeric"},
                silverman_constant=0.9,
                discretization=knn.NAME,
            )

    def test_set_knn_constant_without_discretization_raises(self) -> None:
        with pytest.raises(ValidationError, match="k_neighbors"):
            Config(feature_types={0: "numeric"}, k_neighbors=3)

    def test_set_knn_constant_with_discretization_silverman_raises(self) -> None:
        with pytest.raises(ValidationError, match="k_neighbors"):
            Config(
                feature_types={0: "numeric"},
                k_neighbors=3,
                discretization=silverman.NAME,
            )

    @pytest.mark.parametrize("invalid_value", [0, -1.0, -0.001, np.inf])
    def test_invalid_constant_raises(self, invalid_value: float) -> None:
        with pytest.raises(ValidationError):
            Config(
                feature_types={0: "numeric"},
                silverman_constant=invalid_value,
                discretization=silverman.NAME,
            )


class TestEmptyOrdinalOrder:
    def test_empty_values_order_is_rejected(self) -> None:
        with pytest.raises(ValidationError, match=r"Empty values order for column"):
            Config(
                feature_types={0: "categorical_ordinal"},
                categorical_ordinal_values_order={0: []},
            )
