# Copyright (c) 2025 - 2026 the gower-metric developers
# SPDX-License-Identifier: MIT

"""Tables of Kaufman & Rousseeuw (1990), https://doi.org/10.1002/9780470316801."""

import pandas as pd

# Binary variables for eight people.
PEOPLE = pd.DataFrame.from_dict(
    {
        "Ilan": [1, 0, 1, 1, 0, 0, 1, 0, 0, 0],
        "Jacqueline": [0, 1, 0, 0, 1, 0, 0, 0, 0, 0],
        "Kim": [0, 0, 1, 0, 0, 0, 1, 0, 0, 1],
        "Lieve": [0, 1, 0, 0, 0, 0, 0, 1, 1, 0],
        "Leon": [1, 1, 0, 0, 1, 1, 0, 1, 1, 0],
        "Peter": [1, 1, 0, 0, 1, 0, 1, 1, 0, 0],
        "Talia": [0, 0, 0, 1, 0, 1, 0, 0, 0, 0],
        "Tina": [0, 0, 0, 1, 0, 1, 0, 0, 0, 0],
    },
    orient="index",
    columns=[
        "Sex (Male = 1, Female = 0)",
        "Married (Yes = 1, No = 0)",
        "Fair Hair = 1, Dark Hair = 0",
        "Blue Eyes = 1, Brown Eyes = 0",
        "Wears Glasses (Yes = 1, No = 0)",
        "Round Face = 1, Oval Face = 0",
        "Pessimist = 1, Optimist = 0",
        "Evening Type = 1, Morning Type = 0",
        "Is an Only Child (Yes = 1, No = 0)",
        "Left-Handed = 1, Right-Handed = 0",
    ],
).rename_axis("Person")
