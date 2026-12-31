# Copyright (c) 2025 - 2026 the gower-metric developers
# SPDX-License-Identifier: MIT

from typing import TYPE_CHECKING

import numpy as np

from gower_metric._typing import Record

if TYPE_CHECKING:
    from gower_metric import Gower


def calculate_similarity(gower: "Gower", a: Record, b: Record) -> np.floating:
    """Compute the Gower similarity between two records.

    Args:
        gower (gower_metric.Gower): Fitted Gower instance.
        a (Record): First record of data.
        b (Record): Second record of data.

    Returns:
        np.floating:
            Gower similarity in [0, 1], defined as 1 - distance(a, b),
            or np.nan if a required step has no comparable feature with positive weight.

    Raises:
        IllegalStateError: If fit(X) was not called on ``gower``.
        ValueError: If a record is not a vector or a single row with the
            number and order of columns used in ``fit``.

    Example:
        >>> import pandas as pd
        >>> from gower_metric import Config, Gower
        >>> from gower_metric.utils.similarity import calculate_similarity
        >>> data = pd.DataFrame({
        ...     'feature1': [1.0, 2.0, 3.0, 4.0],
        ...     'feature2': ['A', 'B', 'A', 'C'],
        ... })
        >>> feature_types = {
        ...     'feature1': 'numeric',
        ...     'feature2': 'categorical_nominal',
        ... }
        >>> cfg = Config(
        ...     feature_types=feature_types,
        ... )
        >>> gower = Gower(cfg).fit(data)
        >>> similarity = calculate_similarity(gower, data.iloc[0], data.iloc[1])

    """
    distance = gower(a, b)
    return type(distance)(1.0 - distance)
