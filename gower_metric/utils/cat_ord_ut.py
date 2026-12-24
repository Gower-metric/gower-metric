# Copyright (c) 2025 - 2026 the gower-metric developers
# SPDX-License-Identifier: MIT

from collections import Counter
from collections.abc import Sequence

import numpy as np
import pandas as pd

from gower_metric._typing import ObjectArray


def get_cardinalities_mapping(
    column: Sequence[object] | ObjectArray,
) -> tuple[dict[object, int], list[int]]:
    """Count occurrences of each category value in an ordinal column.

    Args:
        column (Sequence[object] | ObjectArray): A sequence of ordinal values (may include NaN).
            NaN values are ignored in counting.

    Returns:
        tuple[dict[object, int], list[int]]:
            - counts_map: Mapping from each unique category value (excluding NaN) to its count.
            - counts_list: List of counts corresponding to each category value, ordered by sorted category values.

    """
    values: ObjectArray = (
        column if isinstance(column, np.ndarray) else np.asarray(column, dtype=object)
    )
    counts_map: dict[object, int] = Counter(values[~pd.isna(values)])

    unique_vals = sorted(counts_map.keys(), key=str)
    counts_list = [counts_map[val] for val in unique_vals]

    return counts_map, counts_list
