# Copyright (c) 2025 - 2026 the gower-metric developers
# SPDX-License-Identifier: MIT

"""Kaufman & Rousseeuw (1990), https://doi.org/10.1002/9780470316801."""

import numpy as np
import pytest

from gower_metric import Config, Gower
from gower_metric.utils.matrix.distance import calculate_matrix
from tests.conftest import NUMPY_NUMERIC_TYPES
from tests.gower_api.literature.kaufman_rousseeuw1990.reference import PEOPLE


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
        """The distances; 0 <= d <= 1, d(i, i) = 0 and d(i, j) = d(j, i)."""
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
