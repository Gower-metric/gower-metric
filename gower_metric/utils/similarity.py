# Copyright (c) 2027 the gower-metric developers
# SPDX-License-Identifier: MIT

from typing import TYPE_CHECKING

import numpy as np

from gower_metric._typing import Record

if TYPE_CHECKING:
    from gower_metric import Gower


def calculate_similarity(gower: "Gower", a: Record, b: Record) -> np.floating:
    """Compute the Gower similarity between two records.

    The same input checks and warning policies apply as for ``gower(a, b)``.

    Args:
        gower (gower_metric.Gower): Fitted model.
        a (Record): Vector of shape ``(n_features,)`` or one row of shape
            ``(1, n_features)`` in the fitted column order.
        b (Record): Second record in either form.

    Returns:
        np.floating: One minus the distance, in the model's precision.
        An undefined distance gives ``np.nan``.

    Raises:
        IllegalStateError: If the model has not been fitted.
        ValueError: For invalid records, rejected labels or values, or
            missing values in active columns with ``"raise_error"``.
        TypeError: If an active numeric column holds complex numbers.

    Example:
        >>> import pandas as pd
        >>> from gower_metric import Config, Gower
        >>> from gower_metric.utils.similarity import calculate_similarity
        >>> data = pd.DataFrame({"x": [0, 1, 4]})
        >>> gower = Gower(Config(feature_types={"x": "numeric"})).fit(data)
        >>> float(calculate_similarity(gower, data.iloc[0], data.iloc[[1]]))
        0.75

    """
    distance = gower(a, b)
    return type(distance)(1.0 - distance)
