# Copyright (c) 2025 - 2026 the gower-metric developers
# SPDX-License-Identifier: MIT

"""Kaufman & Rousseeuw (1990), https://doi.org/10.1002/9780470316801.

Not checked, as the package does not implement them: Euclidean, Manhattan and
Minkowski distances of raw measurements or z-scores, correlations between variables,
coefficients for binary and nominal variables other than simple matching and Jaccard,
and converting ratio variables to logarithms or ranks.
"""

import numpy as np
import pytest

from gower_metric import Config, Gower
from gower_metric.utils.matrix.distance import calculate_matrix
from gower_metric.utils.similarity import calculate_similarity
from tests.conftest import NUMPY_NUMERIC_TYPES
from tests.gower_api.literature.kaufman_rousseeuw1990.reference import (
    FLOWER_DISTANCES,
    FLOWERS,
    PEOPLE,
    distances,
)


class TestKaufmanRousseeuw1990BinaryVariables:
    """The published binary variables for eight people."""

    @pytest.mark.parametrize("dtype", NUMPY_NUMERIC_TYPES, ids=lambda t: t.__name__)
    @pytest.mark.parametrize(
        ("kind", "published"),
        [
            (
                "binary_symmetric",
                {
                    ("Ilan", "Talia"): 0.4,
                    ("Jacqueline", "Lieve"): 0.3,
                    ("Ilan", "Peter"): 0.5,
                },
            ),
            (
                "binary_asymmetric",
                {("Jacqueline", "Lieve"): 0.750, ("Ilan", "Peter"): 0.714},
            ),
        ],
        ids=["symmetric", "asymmetric"],
    )
    def test_the_published_distances_between_people(
        self,
        kind: str,
        published: dict[tuple[str, str], float],
        dtype: type[np.floating],
    ) -> None:
        """The distances; 0 <= d <= 1, d(i, i) = 0, d(i, j) = d(j, i) and s = 1 - d."""
        config = Config(feature_types=dict.fromkeys(PEOPLE, kind), data_type=dtype)
        gower = Gower(config).fit(PEOPLE)
        d = calculate_matrix(gower, PEOPLE)
        assert d.dtype == dtype
        row = PEOPLE.index.get_loc
        for (one, other), distance in published.items():
            assert round(float(d[row(one), row(other)]), 3) == distance

        # The square matrix mirrors one half and writes its diagonal; these two compute
        # every cell.
        people = PEOPLE.to_numpy()
        assert (calculate_matrix(gower, PEOPLE.iloc[::-1], Y=PEOPLE) == d[::-1]).all()
        assert (np.array([[gower(a, b) for b in people] for a in people]) == d).all()

        assert ((d >= 0) & (d <= 1)).all()
        assert (d == d.T).all()
        # d is 0 exactly where two people agree on every variable: on the diagonal
        # and for Talia and Tina, who are also equally far from everybody else.
        assert ((d == 0) == (people[:, None] == people).all(axis=2)).all()
        assert (d[row("Talia")] == d[row("Tina")]).all()

        # s = 1 - d, so 0 <= s <= 1, s(i, i) = 1 and s(i, j) = s(j, i) follow.
        s = calculate_matrix(gower, PEOPLE, matrix_type="similarity")
        assert s.dtype == dtype
        assert (s == 1 - d).all()
        pairs = [[calculate_similarity(gower, a, b) for b in people] for a in people]
        assert (np.array(pairs) == s).all()

    @pytest.mark.parametrize(
        "kind",
        ["binary_symmetric", "categorical_nominal", "numeric"],
    )
    def test_the_codes_0_and_1_can_be_interchanged(self, kind: str) -> None:
        """Any 0-1 coding gives the same d, as symmetric, nominal or numeric."""
        d = distances(PEOPLE, "binary_symmetric")
        # Interchange no variable, the first, the first two and so on up to all ten.
        for recoded in np.tri(11, 10, k=-1, dtype=int):
            assert (distances(PEOPLE ^ recoded, kind) == d).all()

    @pytest.mark.parametrize(
        "kind",
        ["binary_symmetric", "binary_asymmetric", "categorical_nominal", "numeric"],
    )
    def test_weights_2_and_0(self, kind: str) -> None:
        """Weight 2 is the same as using a variable twice, weight 0 as deleting it."""
        for k, variable in enumerate(PEOPLE):
            twice = distances(PEOPLE.assign(again=PEOPLE[variable]), kind)
            assert (distances(PEOPLE, kind, {k: 2.0}) == twice).all()
            deleted = distances(PEOPLE.drop(columns=variable), kind)
            assert (distances(PEOPLE, kind, {k: 0.0}) == deleted).all()


class TestKaufmanRousseeuw1990MixedVariables:
    """The published variables of mixed types for eighteen garden flowers."""

    @pytest.mark.parametrize("dtype", NUMPY_NUMERIC_TYPES, ids=lambda t: t.__name__)
    def test_the_published_distances_between_flowers(
        self,
        dtype: type[np.floating],
    ) -> None:
        """The distances from six of the eight variables; the other two weigh 0."""
        winters, shadow, tubers, color, soil, preference, height, planting = FLOWERS
        config = Config(
            feature_types={
                winters: "binary_symmetric",
                shadow: "binary_symmetric",
                tubers: "binary_asymmetric",
                color: "categorical_nominal",
                soil: "categorical_ordinal",
                preference: "categorical_ordinal",
                height: "numeric",
                planting: "numeric",
            },
            feature_weights={0: 0.0, 7: 0.0},
            categorical_ordinal_values_order={
                soil: ["1", "2", "3"],
                preference: [str(rank) for rank in range(1, 19)],
            },
            data_type=dtype,
        )
        flowers = FLOWERS.astype({soil: str, preference: str})
        gower = Gower(config).fit(flowers)
        d = calculate_matrix(gower, flowers)
        assert d.dtype == dtype
        # The published distances have three decimals; the dtype adds its own rounding.
        published = np.array(FLOWER_DISTANCES.split(), dtype=np.float64)
        error = np.abs(d[np.tril_indices(18, k=-1)] - published)
        assert (error <= 0.0005 + np.finfo(dtype).eps / 2).all()
        rows = flowers.to_numpy()
        assert (np.array([[gower(a, b) for b in rows] for a in rows]) == d).all()

    def test_colors_can_have_other_codes_or_names(self) -> None:
        """The distances do not depend on the coding of a nominal variable."""
        color = FLOWERS.iloc[:, [3]]
        names = {1: "White", 2: "Yellow", 3: "Pink", 4: "Red", 5: "Blue"}
        differ = color.to_numpy() != color.to_numpy().T
        for coded in (color, color - 1, color.replace(names)):
            assert (distances(coded, "categorical_nominal") == differ).all()

    def test_tubers_alone_cannot_compare_two_plants_without_tubers(self) -> None:
        """An asymmetric variable alone gives no distance for a 0-0 match."""
        tubers = FLOWERS.iloc[:, [2]]
        config = Config(feature_types={tubers.columns[0]: "binary_asymmetric"})
        d = calculate_matrix(Gower(config).fit(tubers), tubers)
        absent = tubers.to_numpy() == 0
        # The book then sets a conventional value or removes a plant; the package gives
        # nan, also for d(i, i), which the book usually takes as 0, so i = j is skipped.
        pairs = ~np.eye(18, dtype=bool)
        assert (np.isnan(d) == (absent & absent.T))[pairs].all()
