# Copyright (c) 2025 - 2026 the gower-metric developers
# SPDX-License-Identifier: MIT

"""Reference for Podani (1999), https://doi.org/10.2307/1224438."""

import numpy as np
import numpy.typing as npt
import pandas as pd

# An ordinal variable for eight objects; T is the number of objects that share the rank.
PARTIALLY_RANKED = pd.DataFrame(
    {
        "value": [1, 2, 1, 4, 1, 2, 2, 1],
        "rank": [2.5, 6, 2.5, 8, 2.5, 6, 6, 2.5],
        "T": [4, 3, 4, 1, 4, 3, 3, 4],
    },
)


def dissimilarities(table: pd.DataFrame) -> npt.NDArray[np.float64]:
    """Return 1 - s for all pairs of objects, from their published ranks and T."""
    r, t = table["rank"].to_numpy(float), table["T"].to_numpy(float)
    moves = abs(r[:, None] - r) - (t[:, None] - 1) / 2 - (t - 1) / 2
    moves[r[:, None] == r] = 0
    ends = (t[r.argmax()] - 1) / 2 + (t[r.argmin()] - 1) / 2
    return np.asarray(moves / (r.max() - r.min() - ends))
