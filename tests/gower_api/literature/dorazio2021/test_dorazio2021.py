# Copyright (c) 2025 - 2026 the gower-metric developers
# SPDX-License-Identifier: MIT

"""D'Orazio (2021), https://doi.org/10.48550/arXiv.2101.02481.

The package only approximates the nearest neighbours, and it does
not raise the two-step threshold by itself when no pair is within it.
"""

import numpy as np
import pandas as pd
import pytest

from gower_metric import Config, Gower
from gower_metric.utils.matrix.distance import calculate_matrix
from tests.conftest import NUMPY_NUMERIC_TYPES
from tests.gower_api.literature.dorazio2021.reference import GENDER_AND_AGE


class TestDOrazio2021GenderAndAge:
    """The published example of two individuals compared by gender and age."""

    @pytest.mark.parametrize("dtype", NUMPY_NUMERIC_TYPES, ids=lambda t: t.__name__)
    @pytest.mark.parametrize(
        ("variables", "published", "decimals"),
        [(["Sex"], "d.Sex", 2), (["Age"], "d.age", 2), (["Sex", "Age"], "Gower", 4)],
        ids=["gender", "age", "both"],
    )
    def test_the_published_distances(
        self,
        variables: list[str],
        published: str,
        decimals: int,
        dtype: type[np.floating],
    ) -> None:
        """The distances by gender alone, by age alone and by both."""
        first = GENDER_AND_AGE[["Sex1", "Age1"]].set_axis(["Sex", "Age"], axis=1)
        second = GENDER_AND_AGE[["Sex2", "Age2"]].set_axis(["Sex", "Age"], axis=1)
        people = pd.concat([first, second])[variables]
        kinds = {"Sex": "categorical_nominal", "Age": "ratio_scale_interval"}
        config = Config(
            feature_types={name: kinds[name] for name in variables},
            data_type=dtype,
        )
        gower = Gower(config).fit(people)
        d = calculate_matrix(gower, people)
        assert d.dtype == dtype
        pairs = np.round(d[:10, 10:].diagonal().astype(float), decimals)
        assert pairs.tolist() == GENDER_AND_AGE[published].tolist()
        rows = people.to_numpy()
        assert (np.array([[gower(a, b) for b in rows] for a in rows]) == d).all()
