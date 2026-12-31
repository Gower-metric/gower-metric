====================
Basic examples
====================

Here we provide some basic code examples to demonstrate how to use the package with different types of data.

Some examples carry a label:

.. admonition:: As published
   :class: tip

   A cited publication gives this rule. Unless the box says otherwise, the data and the results are the ones it prints.

.. admonition:: Package extension
   :class: note

   The rule is ours: the publications do not cover the case, leave the choice open, or have another rule that stays
   the default.

----------------------
Calculating distances
----------------------

.. code-block:: python

    import numpy as np

    from gower_metric import Config, Gower

    data = np.array([[1, 'a', 3.5], [2, 'b', 4.0], [3, 'a', 2.5], [4, 'c', 5.0]], dtype=object)

    feature_types = {
        0: "ratio_scale_interval",
        1: "categorical_nominal",
        2: "ratio_scale_interval"
    }

    cfg = Config(
        feature_types=feature_types,
    )
    gower = Gower(cfg)
    gower.fit(data)

.. note::
   
   When passing numpy arrays with mixed data types, ensure that the array's dtype is set to *object* to accommodate different types of data.

We can also pass pandas DataFrames directly:

.. code-block:: python

    import pandas as pd

    from gower_metric import Config, Gower

    df = pd.DataFrame({
        "age": [23, 45, 23, 31],
        "gender": ["Female", "Male", "Female", "Male"],
        "income": [35000, 81000, 40000, 30000],
        "married": [0, 1, 1, 0],
        "infected": [1, 1, 0, 0],
    })

    feature_types = {
        "age": "ratio_scale_interval",
        "gender": "categorical_nominal",
        "income": "numeric",
        "married": "binary_symmetric",
        "infected": "binary_asymmetric",
    }
    cfg = Config(
        feature_types=feature_types,
        scale_method="iqr",
    )
    gower = Gower(cfg).fit(df)

.. admonition:: As published
   :class: tip

   D'Orazio (2021), Table 2. The distance is the mean over the features. Another category counts as 1, and a numeric
   difference is divided by the range, here 100 - 15 = 85.

.. code-block:: python

    import pandas as pd

    from gower_metric import Config, Gower

    people = pd.DataFrame({
        "sex": ["F", "F", "M", "M"],
        "age": [15, 58, 58, 100],
    })
    cfg = Config(feature_types={"sex": "categorical_nominal", "age": "numeric"})
    gower = Gower(cfg).fit(people)

    for other in (1, 2, 3):
        print(f"{gower(people.iloc[0], people.iloc[other]):.4f}")
    # 0.2529  same sex, 43 years apart
    # 0.7529  another sex, 43 years apart
    # 1.0000  another sex, both ends of the range

.. admonition:: As published
   :class: tip

   Kaufman and Rousseeuw (1990), Table 9 and p. 27: four of the eight people, described by ten binary features. As
   ``binary_symmetric``, a shared 0 is an agreement. As ``binary_asymmetric``, it is left out of the comparison. The
   choice changes which pair is closer. The authors consider these features symmetric and show the second result for
   contrast.

.. code-block:: python

    import numpy as np

    from gower_metric import Config, Gower

    ilan = [1, 0, 1, 1, 0, 0, 1, 0, 0, 0]
    jacqueline = [0, 1, 0, 0, 1, 0, 0, 0, 0, 0]
    lieve = [0, 1, 0, 0, 0, 0, 0, 1, 1, 0]
    peter = [1, 1, 0, 0, 1, 0, 1, 1, 0, 0]
    data = np.array([ilan, jacqueline, lieve, peter], dtype=object)

    for kind in ("binary_symmetric", "binary_asymmetric"):
        gower = Gower(Config(feature_types=dict.fromkeys(range(10), kind))).fit(data)
        print(kind, f"{gower(data[1], data[2]):.3f} {gower(data[0], data[3]):.3f}")
    # binary_symmetric 0.300 0.500    Jacqueline and Lieve are closer
    # binary_asymmetric 0.750 0.714   Ilan and Peter are closer

-------------------------
Calculating similarities
-------------------------

Package provides an option to calculate similarities instead of distances.

.. code-block:: python

    import numpy as np

    from gower_metric import Config, Gower
    from gower_metric.utils.similarity import calculate_similarity

    data = np.array([[1, 'a'], [2, 'b'], [3, 'a'], [4, 'c']], dtype=object)

    feature_types = {
        0: "ratio_scale_interval",
        1: "categorical_nominal",
    }

    cfg = Config(
        feature_types=feature_types,
    )
    gower = Gower(cfg).fit(data)
    
    similarity = calculate_similarity(gower, data[0], data[1])

.. admonition:: As published
   :class: tip

   Gower (1971), p. 870. A missing value leaves the feature out for that pair only, so individual 2 is compared with
   the others on three features, and individuals 1 and 3 on all four.

.. code-block:: python

    import numpy as np

    from gower_metric import Config, Gower
    from gower_metric.utils.matrix.distance import calculate_matrix

    individuals = np.array([
        [False, False, True, True],
        [True, True, True, None],
        [True, True, True, True],
    ], dtype=object)
    feature_types = dict.fromkeys(range(4), "binary_symmetric")

    gower = Gower(Config(feature_types=feature_types)).fit(individuals)
    print(calculate_matrix(gower, individuals, matrix_type="similarity").round(3))
    # [[1.    0.333 0.5  ]
    #  [0.333 1.    1.   ]
    #  [0.5   1.    1.   ]]

.. admonition:: Package extension
   :class: note

   The published rule above is the default. ``missing_strategy="max_dist"`` counts a missing value as a full
   difference instead, so individuals 2 and 3 are no longer identical, though they agree on everything that is known.

.. code-block:: python

    cfg = Config(feature_types=feature_types, missing_strategy="max_dist")
    gower = Gower(cfg).fit(individuals)
    print(calculate_matrix(gower, individuals, matrix_type="similarity").round(3))
    # [[1.   0.25 0.5 ]
    #  [0.25 1.   0.75]
    #  [0.5  0.75 1.  ]]
