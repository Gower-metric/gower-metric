# Copyright (c) 2025 - 2026 the gower-metric developers
# SPDX-License-Identifier: MIT

from collections import Counter
from collections.abc import Sequence

import numpy as np
import pandas as pd

from gower_metric._typing import ObjectArray
from gower_metric.utils.to_array import as_labels


def get_cardinalities_mapping(
    column: Sequence[object] | ObjectArray,
) -> dict[object, int]:
    """Count occurrences of each category value in an ordinal column.

    Args:
        column (Sequence[object] | ObjectArray): A sequence of ordinal values (may include NaN).
            NaN values are ignored in counting.

    Returns:
        dict[object, int]: Mapping from each unique category value (excluding NaN) to its count.

    """
    values: ObjectArray = (
        column if isinstance(column, np.ndarray) else np.asarray(column, dtype=object)
    )
    return Counter(as_labels(values[~pd.isna(values)], bytes))
