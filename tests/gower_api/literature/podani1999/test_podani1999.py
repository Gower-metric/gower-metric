# Copyright (c) 2025 - 2026 the gower-metric developers
# SPDX-License-Identifier: MIT

"""Podani (1999), https://doi.org/10.2307/1224438.

Not checked, as the package does not implement it: the metric version of the
coefficient, with relative rank differences.
"""

import numpy as np
import pytest

from gower_metric import Config, Gower
from gower_metric.utils.matrix.distance import calculate_matrix
from tests.conftest import NUMPY_NUMERIC_TYPES
from tests.gower_api.literature.podani1999.reference import (
    PARTIALLY_RANKED,
    dissimilarities,
)


class TestPodani1999OrdinalVariables:
    """The published ordinal variable for eight objects."""

    @pytest.mark.parametrize("dtype", NUMPY_NUMERIC_TYPES, ids=lambda t: t.__name__)
    def test_the_published_dissimilarities(self, dtype: type[np.floating]) -> None:
        """The moves from one object to the other, divided by the most possible."""
        values = PARTIALLY_RANKED[["value"]].astype(str)
        config = Config(
            feature_types={"value": "categorical_ordinal"},
            categorical_ordinal_values_order={"value": ["1", "2", "4"]},
            categorical_ordinal_calculation_type="podani",
            data_type=dtype,
        )
        gower = Gower(config).fit(values)
        d = calculate_matrix(gower, values)
        assert d.dtype == dtype
        for (one, other), dissimilarity in {(1, 2): 0.25, (1, 4): 1.0}.items():
            assert d[one - 1, other - 1] == dissimilarity
        assert (d == dissimilarities(PARTIALLY_RANKED)).all()
        rows = values.to_numpy()
        assert (np.array([[gower(a, b) for b in rows] for a in rows]) == d).all()
