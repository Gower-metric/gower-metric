# Copyright (c) 2025 - 2026 the gower-metric developers
# SPDX-License-Identifier: MIT

"""Reference for D'Orazio (2021), https://doi.org/10.48550/arXiv.2101.02481."""

import pandas as pd

# Gower's distance between two individuals, by gender and age.
GENDER_AND_AGE = pd.DataFrame(
    [
        ["M", "M", 0, 15, 15, 0, 0.0000],
        ["M", "M", 0, 15, 36, 0.25, 0.1235],
        ["F", "F", 0, 15, 58, 0.51, 0.2529],
        ["F", "F", 0, 15, 78, 0.74, 0.3706],
        ["F", "F", 0, 15, 100, 1, 0.5000],
        ["M", "F", 1, 15, 15, 0, 0.5000],
        ["M", "F", 1, 15, 36, 0.25, 0.6235],
        ["F", "M", 1, 15, 58, 0.51, 0.7529],
        ["F", "M", 1, 15, 78, 0.74, 0.8706],
        ["F", "M", 1, 15, 100, 1, 1.0000],
    ],
    columns=["Sex1", "Sex2", "d.Sex", "Age1", "Age2", "d.age", "Gower"],
)
