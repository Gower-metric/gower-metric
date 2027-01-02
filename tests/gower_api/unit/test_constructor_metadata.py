# Copyright (c) 2027 the gower-metric developers
# SPDX-License-Identifier: MIT

import pickle
from collections import UserString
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


@pytest.mark.parametrize(
    ("method", "setting", "value"),
    [
        (None, "discretization", "silvermann"),
        ("knn", "k_neighbors", 0),
        ("silverman", "silverman_constant", np.inf),
        ("silverman", "k_neighbors", 1),
        (None, "conditional_distances_threshold_coeff", 2),
        (None, "scale_method", "bad"),
        (None, "missing_strategy", "bad"),
        (None, "out_of_range", "bad"),
        (None, "categorical_ordinal_calculation_type", "bad"),
        (None, "handle_unseen_categorical_ordinal", "bad"),
        (None, "handle_unseen_categorical_nominal", "bad"),
        (None, "handle_unseen_binary_symmetric", "bad"),
        (None, "handle_unseen_binary_asymmetric", "bad"),
        (None, "skip_oor", "False"),
        (None, "categorical_ordinal_values_order", ["a", "b"]),
        (None, "binary_symmetric_value_order", []),
        (None, "binary_asymmetric_value_order", "ab"),
    ],
)
def test_fit_rechecks_edited_settings(
    method: str | None,
    setting: str,
    value: object,
) -> None:
    data = [[0], [1], [2]]
    gower = Gower(Config(feature_types={0: "numeric"})).fit(data)
    gower.discretization = method
    setattr(gower, setting, value)
    assert gower([0], [1]) == 0.5
    field = "skip_out_of_range_validation" if setting == "skip_oor" else setting
    with pytest.raises(ValueError, match=field):
        gower.fit(data)
    assert not gower.is_fitted


def test_fit_uses_the_values_converted_by_config() -> None:
    model: Any = Gower(Config(feature_types={0: "numeric"}, data_type=np.float64))
    model.discretization = "knn"
    model.k_neighbors = 2.0
    model.conditional_distances = "false"
    model.data_type = None
    model.fit([[0], [1], [2], [3]])
    assert type(model.k_neighbors) is int
    assert model.conditional_distances is False
    assert model.data_type is np.float32
    assert model([0], [2]) == 0
    model.discretization = "silverman"
    model.k_neighbors = None
    model.silverman_constant = "1.2"
    model.fit([[0], [1], [2], [3]])
    assert model.silverman_constant == 1.2


@pytest.mark.parametrize(
    ("key", "order", "observed"),
    [
        (0, [1, 2], [1, 2]),
        (0, np.array([1, 2]), [1, 2]),
        ("o", pd.Index([1, 2]), [1, 2]),
        ("o", pd.Series(["a", "b", pd.NA]), ["a", "b"]),
        (0, ["a", "b", 3], ["a", "b"]),
        (0, "ab", ["a", "b"]),
        (0, {"a", "b"}, ["a", "b"]),
        (0, np.array([["a", "b"]]), ["a", "b"]),
        ("o", [], ["a", "b"]),
        ("o", None, ["a", "b"]),
    ],
)
def test_refit_checks_all_declared_ordinal_levels(
    key: int | str,
    order: object,
    observed: list[object],
) -> None:
    data = pd.DataFrame({"o": ["a", "b"], "n": [0, 1]})
    cfg = Config(
        feature_types={"o": "categorical_ordinal", "n": "numeric"},
        categorical_ordinal_values_order={"o": ["a", "b"]},
    )
    model: Any = Gower(cfg).fit(data)
    model.categorical_ordinal_values_order[key] = order
    with pytest.raises(ValueError, match="categorical_ordinal_values_order"):
        model.fit_transform(pd.DataFrame({"n": [0, 1], "o": observed}))
    assert not model.is_fitted


@pytest.mark.parametrize(
    "levels",
    [
        [b"b", b"a"],
        np.array(["b", "a"]),
        pd.Index(["b", "a"]),
        pd.Series(["b", "a"], index=[1, 0]),
    ],
)
def test_fit_converts_levels_without_replacing_the_order(levels: object) -> None:
    cfg = Config(
        feature_types={0: "categorical_ordinal"},
        categorical_ordinal_values_order={0: ["a", "b"]},
        categorical_ordinal_calculation_type="podani",
    )
    model: Any = Gower(cfg)
    model.categorical_ordinal_values_order[0] = levels
    np.testing.assert_array_equal(model.fit_transform([["a"], ["b"]]), [[1], [0]])
    assert model.categorical_ordinal_values_order[0] is levels


@pytest.mark.parametrize(
    "order",
    [None, np.nan, 1.25, np.array("a"), np.array([1, 0], dtype=">i4").data],
)
def test_inactive_order_can_be_fixed_by_name(order: object) -> None:
    data = pd.DataFrame({"o": ["a", "b"], "n": [0, 1]})
    cfg = Config(
        feature_types={"o": "categorical_ordinal", "n": "numeric"},
        categorical_ordinal_values_order={"o": ["a", "b"]},
    )
    model: Any = Gower(cfg).fit(data)
    model.feature_types = {"o": "categorical_nominal", "n": "numeric"}
    model.categorical_ordinal_values_order[0] = order
    assert model.fit(data).is_fitted
    if isinstance(order, float):
        model = pickle.loads(pickle.dumps(model))  # noqa: S301
        model.feature_types = dict(model.feature_types)
        model.fit(data.to_numpy())
    model.feature_types = cfg.feature_types
    with pytest.raises(ValueError, match="categorical_ordinal_values_order"):
        model.fit(data)
    model.categorical_ordinal_values_order["o"] = ["b", "a"]
    moved = data[["n", "o"]]
    assert model.fit_transform(moved)["o"].tolist() == [1, 0]
    assert model.categorical_ordinal_values_order == {1: ["b", "a"]}
    model.categorical_ordinal_values_order.update({1: None, "o": ["a", "b"]})
    with pytest.raises(ValueError, match="two values"):
        model.fit(moved)


@pytest.mark.parametrize("kind", ["binary_symmetric", "binary_asymmetric"])
@pytest.mark.parametrize(
    "order",
    [
        None,
        "ab",
        UserString("ab"),
        b"ab",
        bytearray(b"ab"),
        {"a", "b"},
        frozenset("ab"),
        {"a": 0, "b": 1},
        np.array([["a", "b"]]),
        pd.DataFrame(columns=["a", "b"]),
    ],
)
def test_refit_requires_a_binary_pair(kind: str, order: object) -> None:
    data = pd.DataFrame({"b": ["a", "b"]})
    setting = f"{kind}_value_order"
    model = Gower(Config(feature_types={"b": kind}))
    setattr(model, setting, {"b": ["a", "b"]})
    model.fit(data)
    getattr(model, setting)[0] = order
    with pytest.raises(ValueError, match=setting):
        model.fit_transform(data)
    assert not model.is_fitted


def test_a_named_order_cannot_hide_a_binary_iterator() -> None:
    data = pd.DataFrame({"b": [0, 1]})
    model: Any = Gower(Config(feature_types={"b": "binary_asymmetric"})).fit(data)
    pair = iter([0, 1])
    model.binary_asymmetric_value_order = {0: pair, "b": [0, 1]}
    with pytest.raises(ValueError, match="ordered pair"):
        model.fit(data)
    assert next(pair) == 0


@pytest.mark.parametrize(
    "order",
    [
        range(1, -1, -1),
        memoryview(b"\x01\x00"),
        np.array([1, 0]),
        pd.Index([1, 0]),
        pd.Series([1, 0]),
        pd.array([1, 0]),
    ],
)
def test_edited_binary_order_keeps_its_container(order: object) -> None:
    data = [[0, 0], [0, 1], [1, 0]]
    cfg = Config(feature_types={0: "binary_asymmetric", 1: "numeric"})
    model: Any = Gower(cfg).fit(data)
    model.binary_asymmetric_value_order = {0: order}
    assert model.fit(data).fit(data)(data[0], data[1]) == 0.5
    assert model.binary_asymmetric_value_order[0] is order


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

        res1 = transformed["feature1"].to_numpy()
        np.testing.assert_array_equal(res1, [0.0, 1.0, 0.0, 1.0])
        res2 = transformed["feature2"].to_numpy()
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
        res_train = t_train["ord"].to_numpy()

        np.testing.assert_array_equal(res_train, [0.0, 1.0])

        t_test = gower.transform(X_test)
        res_test = t_test["ord"].to_numpy()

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

        res = transformed["feature1"].to_numpy()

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
