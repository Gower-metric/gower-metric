# Copyright (c) 2025 - 2026 the gower-metric developers
# SPDX-License-Identifier: MIT

"""D'Orazio (2021), https://arxiv.org/abs/2101.02481.

Step one of conditional distances: the variables its threshold counts, and the
pairs that go on to step two.
"""

import sys
from typing import Literal

import numpy as np
import pytest

from gower_metric import Config, Gower
from gower_metric.utils.matrix.distance import calculate_matrix
from tests.conftest import NUMPY_NUMERIC_TYPES


@pytest.mark.parametrize("dtype", NUMPY_NUMERIC_TYPES, ids=lambda t: t.__name__)
@pytest.mark.parametrize("missing_strategy", ["ignore", "max_dist"])
def test_step_one_variables_of_weight_zero_count_as_removed(
    dtype: type[np.floating],
    missing_strategy: Literal["ignore", "max_dist"],
) -> None:
    """Step-one variables of weight 0 give the distances of the table without them."""
    step_one = ["categorical_nominal", "binary_symmetric", "binary_asymmetric"]
    types = dict(enumerate([*step_one, "categorical_nominal", *step_one, "numeric"]))
    rng = np.random.default_rng(0)
    raw = np.empty((12, 8), dtype=object)
    raw[:, [0, 3, 4]] = rng.choice(np.array(["A", "B"], dtype=object), size=(12, 3))
    raw[:, [1, 2, 5, 6]] = rng.integers(0, 2, size=(12, 4))
    raw[rng.random(raw.shape) < 0.1] = None
    raw[:, 7] = np.arange(12.0)
    # Missing values in each weight-0 column of row 2 and a shared absence of the
    # weight-0 binary asymmetric variable in rows 0, 1 and 5; rows 2 and 5 tie.
    raw[2, 4:7] = None
    raw[[0, 1, 5], 6] = 0
    # Row 0 against rows 1-5 and 8, step one against 1/4: 0.3, 0.25, 0.1, 0 or 0.3
    # (max_dist) with a kept value missing, 0.25, and likewise 1.25 / 4.5 or 0.35.
    raw[[0, 1, 2, 3, 4, 5, 8], :4] = [
        ["A", 0, 1, "A"],
        ["A", 0, 1, "B"],
        ["A", 0, 0, "A"],
        ["B", 0, 1, "A"],
        ["A", 0, 1, None],
        ["A", 0, 0, "A"],
        [None, 0, 0, "A"],
    ]
    weights = {0: 0.5, 1: 1.75, 2: 1.25, 3: 1.5}

    def fitted(columns: list[int], feature_weights: dict[int, float]) -> Gower:
        cfg = Config(
            feature_types={i: types[c] for i, c in enumerate(columns)},
            feature_weights=feature_weights,
            conditional_distances=True,
            missing_strategy=missing_strategy,
            data_type=dtype,
        )
        return Gower(cfg).fit(raw[:, columns])

    weighted = fitted(list(range(8)), weights | dict.fromkeys([4, 5, 6], 0.0))
    kept = [0, 1, 2, 3, 7]
    expected = calculate_matrix(fitted(kept, weights), raw[:, kept])
    at_one = [True, False, False, missing_strategy == "max_dist", False, True]
    assert list(expected[0, [1, 2, 3, 4, 5, 8]] == 1) == at_one
    np.testing.assert_array_equal(calculate_matrix(weighted, raw), expected)


def _first_pair(
    dtype: type[np.floating],
    weights: list[float],
    differ: int,
    coeff: int = 1,
    missing: int = 0,
) -> tuple[float, float]:
    """Return the matrix's and the call's distance of a pair 1/4 apart in step two."""
    n = len(weights)
    X = np.zeros((3, n + 1))
    X[1, n - differ : n] = 1
    X[1, :missing] = np.nan
    X[2] = 1
    X[1, n] = 0.25
    cfg = Config(
        feature_types=dict.fromkeys(range(n), "categorical_nominal") | {n: "numeric"},
        feature_weights=dict(enumerate([*weights, 1.0])),
        conditional_distances=True,
        conditional_distances_threshold_coeff=coeff,
        data_type=dtype,
    )
    gower = Gower(cfg).fit(X)
    return float(calculate_matrix(gower, X)[0, 1]), float(gower(X[0], X[1]))


@pytest.mark.parametrize("dtype", NUMPY_NUMERIC_TYPES, ids=lambda t: t.__name__)
@pytest.mark.parametrize(
    "weights",
    [
        [0.3, 0.9, 0.6],
        [0.7, 0.9, 0.8],
        [6.591, 8.878, 8.377, 4.446, 7.073],
        [790342, 6645926, 2785229, 3200283, 3355445],
        [1] * 2051,
    ],
    ids=["tenths", "more tenths", "thousandths", "millions", "2051 columns"],
)
def test_a_tie_with_the_threshold_goes_on_to_step_two(
    dtype: type[np.floating],
    weights: list[float],
) -> None:
    """The last weight is exactly 1/p_cat of the sum, whatever the float type holds."""
    assert _first_pair(dtype, weights, 1) == (0.25, 0.25)


@pytest.mark.parametrize("dtype", NUMPY_NUMERIC_TYPES, ids=lambda t: t.__name__)
def test_a_pair_just_above_the_threshold_gets_one(dtype: type[np.floating]) -> None:
    """19/113 is above 20/119, and so is a third weight a little above the others."""
    assert _first_pair(dtype, [1] * 119, 19, 20, missing=6) == (1, 1)
    assert _first_pair(dtype, [1, 1, 1 + 1e-9], 1) == (1, 1)
    assert _first_pair(dtype, [1e15, 1e15 + 1], 1) == (1, 1)
    assert _first_pair(dtype, [1, np.nextafter(1.0, 2.0)], 1) == (1, 1)
    assert _first_pair(dtype, [1, 8], 1) == (1, 1)
    assert _first_pair(dtype, [1.0] * 2050 + [np.nextafter(4.0, 0.0)], 1) == (1, 1)


@pytest.mark.parametrize("dtype", NUMPY_NUMERIC_TYPES, ids=lambda t: t.__name__)
def test_equal_step_one_weights_act_as_unit_weights(dtype: type[np.floating]) -> None:
    """A common factor cancels even for the smallest positive weight."""
    unit = float(np.finfo(float).smallest_subnormal)
    assert _first_pair(dtype, [unit] * 5, 2) == (1, 1)
    assert _first_pair(dtype, [unit] * 5 + [0.0], 2) == (0.25, 0.25)
    assert _first_pair(dtype, [0.0] + [2 * unit] * 5, 1, missing=2) == (1, 1)
    # A missing feature still counts when deciding whether weights are equal.
    assert _first_pair(dtype, [unit, 2 * unit] + [unit] * 4, 1, missing=2) == (
        0.25,
        0.25,
    )


@pytest.mark.parametrize("dtype", NUMPY_NUMERIC_TYPES, ids=lambda t: t.__name__)
def test_step_one_keeps_a_possible_tie_before_rescaling(
    dtype: type[np.floating],
) -> None:
    """Weights rounding to even include the midpoint at either end."""
    unit = np.finfo(float).smallest_subnormal
    # 3.5 / (2.5 + 4.5 + 3.5) = 1/3 in units of the smallest subnormal.
    assert _first_pair(dtype, [2 * unit, 4 * unit, 4 * unit], 1) == (0.25, 0.25)
    assert _first_pair(dtype, [205, 239, 217, 661 / 3], 1) == (0.25, 0.25)


def test_missing_large_weight_cannot_merge_two_smaller_weights() -> None:
    """Halving the weights for storage rounds the last two to the same value."""
    info = np.finfo(float)
    m = 2 * info.tiny
    weights = [info.max, 1.0, np.nextafter(m, 0.0), m]
    assert _first_pair(np.float64, weights, 1, coeff=2, missing=2) == (1, 1)


def test_a_huge_coefficient_sends_every_pair_to_step_two() -> None:
    """From p_cat on, every coefficient means the same."""
    assert _first_pair(np.float32, [1, 1, 1], 3, sys.maxsize) == (0.25, 0.25)
