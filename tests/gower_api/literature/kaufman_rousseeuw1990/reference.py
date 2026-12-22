# Copyright (c) 2025 - 2026 the gower-metric developers
# SPDX-License-Identifier: MIT

"""Reference for Kaufman & Rousseeuw (1990), https://doi.org/10.1002/9780470316801."""

import numpy as np
import numpy.typing as npt
import pandas as pd

from gower_metric import Config, Gower
from gower_metric.utils.matrix.distance import calculate_matrix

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

# Characteristics of some garden flowers.
FLOWERS = pd.DataFrame.from_dict(
    {
        "1. Begonia (Bertinii boliviensis)": [0, 1, 1, 4, 3, 15, 25, 15],
        "2. Broom (Cytisus praecox)": [1, 0, 0, 2, 1, 3, 150, 50],
        "3. Camellia (Japonica)": [0, 1, 0, 3, 3, 1, 150, 50],
        "4. Dahlia (Tartini)": [0, 0, 1, 4, 2, 16, 125, 50],
        "5. Forget-me-not (Myosotis sylvatica)": [0, 1, 0, 5, 2, 2, 20, 15],
        "6. Fuchsia (Marinka)": [0, 1, 0, 4, 3, 12, 50, 40],
        "7. Geranium (Rubin)": [0, 0, 0, 4, 3, 13, 40, 20],
        "8. Gladiolus (Flowersong)": [0, 0, 1, 2, 2, 7, 100, 15],
        "9. Heather (Erica carnea)": [1, 1, 0, 3, 1, 4, 25, 15],
        "10. Hydrangea (Hortensis)": [1, 1, 0, 5, 2, 14, 100, 60],
        "11. Iris (Versicolor)": [1, 1, 1, 5, 3, 8, 45, 10],
        "12. Lily (Lilium regale)": [1, 1, 1, 1, 2, 9, 90, 25],
        "13. Lily-of-the-valley (Convallaria)": [1, 1, 0, 1, 2, 6, 20, 10],
        "14. Peony (Paeonia lactiflora)": [1, 1, 1, 4, 2, 11, 80, 30],
        "15. Pink Carnation (Dianthus)": [1, 0, 0, 3, 2, 10, 40, 20],
        "16. Red Rose (Rosa rugosa)": [1, 0, 0, 4, 2, 18, 200, 60],
        "17. Scotch Rose (Rosa pimpinella)": [1, 0, 0, 2, 2, 17, 150, 60],
        "18. Tulip (Tulipa sylvestris)": [0, 0, 1, 2, 1, 5, 25, 10],
    },
    orient="index",
    columns=[
        "Winters (Yes = 1, No = 0)",
        "Shadow (Yes = 1, No = 0)",
        "Tubers (Yes = 1, No = 0)",
        "Color of Flowers (White = 1, Yellow = 2, Pink = 3, Red = 4, Blue = 5)",
        "Soil (Dry = 1, Normal = 2, Humid = 3)",
        "Preference (Low = 1, High = 18)",
        "Height (cm)",
        "Planting distance (cm)",
    ],
).rename_axis("Garden Flower")

# Distances between the flowers: the lower triangle, one row for each flower from the
# second on. Winters and planting distance were not used.
FLOWER_DISTANCES = """
.900
.586 .624
.352 .567 .754
.549 .656 .456 .734
.219 .817 .441 .525 .451
.367 .640 .663 .358 .652 .223
.565 .336 .688 .278 .623 .679 .531
.608 .551 .374 .794 .329 .522 .723 .682
.496 .685 .508 .543 .230 .379 .578 .569 .501
.254 .813 .499 .569 .332 .377 .554 .477 .558 .360
.369 .698 .551 .434 .467 .483 .669 .362 .526 .392 .301
.510 .680 .503 .695 .247 .404 .605 .584 .329 .383 .459 .261
.173 .727 .580 .257 .477 .288 .473 .391 .536 .381 .312 .196 .438
.646 .505 .528 .471 .516 .535 .335 .418 .387 .514 .608 .556 .469 .547
.608 .532 .756 .256 .788 .537 .337 .534 .859 .558 .825 .690 .741 .513 .472
.719 .265 .688 .366 .721 .670 .469 .311 .792 .491 .769 .634 .674 .624 .405 .267
.598 .302 .822 .450 .617 .758 .592 .172 .510 .741 .548 .516 .598 .526 .480 .706 .483
"""


def distances(
    table: pd.DataFrame,
    kind: str,
    weights: dict[int, float] | None = None,
) -> npt.NDArray[np.floating]:
    """Return the package's distances; the matrix and the single calls must agree."""
    config = Config(feature_types=dict.fromkeys(table, kind), feature_weights=weights)
    gower = Gower(config).fit(table)
    d = calculate_matrix(gower, table)
    rows = table.to_numpy()
    pairs = [[gower(a, b) for b in rows] for a in rows]
    np.testing.assert_array_equal(pairs, d)
    return d
