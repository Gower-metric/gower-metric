==================
Advanced examples
==================

In this section we will show how to use weighting of features, categorical ordinal data type, Podani's optimization,
and practical train/test split workflows with full ``Config`` usage.

The green and blue boxes mean the same as in :doc:`basic_examples`: "As published" is a rule from a cited publication,
"Package extension" is ours.

----------------
Passing weights
----------------

You can pass weights to features when calculating distances or similarities. This allows you to give more importance to certain features over others.

.. code-block:: python

    import numpy as np

    from gower_metric import Config, Gower

    data = np.array([[1, 'a', 3.5], [2, 'b', 4.0], [3, 'a', 2.5], [4, 'c', 5.0]], dtype=object)

    feature_types = {
        0: "ratio_scale_interval",
        1: "categorical_nominal",
        2: "ratio_scale_interval"
    }

    weights = {
        0: 0.5,
        1: 2.0,
        2: 1.0
    }

    cfg = Config(
        feature_types=feature_types,
        feature_weights=weights,
    )
    gower = Gower(cfg).fit(data)

.. admonition:: As published
   :class: tip

   D'Orazio (2021), eq. [5]: each difference is multiplied by the weight of its feature, and the sum is divided by the
   sum of the weights. The people are from Table 2; the weights, and so the second result, are ours.

.. code-block:: python

    import pandas as pd

    from gower_metric import Config, Gower

    people = pd.DataFrame({"sex": ["F", "M", "M"], "age": [15, 58, 100]})
    feature_types = {"sex": "categorical_nominal", "age": "numeric"}

    equal = Gower(Config(feature_types=feature_types)).fit(people)
    print(f"{equal(people.iloc[0], people.iloc[1]):.4f}")  # 0.7529 = (1 + 43/85) / 2

    # Weights go by column position: sex 1, age 3.
    weighted = Gower(Config(feature_types=feature_types, feature_weights={0: 1.0, 1: 3.0})).fit(people)
    print(f"{weighted(people.iloc[0], people.iloc[1]):.4f}")  # 0.6294 = (1 + 3 * 43/85) / 4

----------------------------
Categorical ordinal example
----------------------------

Here things get a bit more tricky. When dealing with categorical ordinal data, we need to provide an additional mapping that defines the order of the categories.

.. code-block:: python

    import numpy as np

    from gower_metric import Config, Gower

    data = np.array([
        [1, 'low', 3.5],
        [2, 'medium', 4.0],
        [3, 'high', 2.5],
        [4, 'medium', 5.0]
    ], dtype=object)

    feature_types = {
        0: "ratio_scale_interval",
        1: "categorical_ordinal",
        2: "ratio_scale_interval"
    }

    ordinal_mappings = {
        1: ['low', 'medium', 'high']
    }

    cfg = Config(
        feature_types=feature_types,
        categorical_ordinal_values_order=ordinal_mappings,
    )
    gower = Gower(cfg)
    gower.fit(data)

.. admonition:: As published
   :class: tip

   Podani (1999), p. 335 and the third row of Table 1. The distance counts the moves between neighbours needed to bring
   one object to the place of the other, divided by the largest possible number, here 4. Objects 1 and 2 are one move
   apart. Objects 1 and 4 are four moves apart, because the three objects with the value 2 lie between them.

.. code-block:: python

    import pandas as pd

    from gower_metric import Config, Gower

    df = pd.DataFrame({"score": ["1", "2", "1", "4", "1", "2", "2", "1"]})
    cfg = Config(
        feature_types={"score": "categorical_ordinal"},
        categorical_ordinal_values_order={"score": ["1", "2", "4"]},
        categorical_ordinal_calculation_type="podani",
    )
    gower = Gower(cfg).fit(df)

    print(gower(df.iloc[0], df.iloc[1]))  # 0.25
    print(gower(df.iloc[0], df.iloc[3]))  # 1.0

-------------------------
More class functionality
-------------------------

On top of the examples before, we can also play with other class functionalities, mostly for numerical data but not only.

.. code-block:: python

    import numpy as np

    from gower_metric import Config, Gower

    DTYPE = np.float64

    data = np.array([
        [1, 'low', 3.5, 'red'],
        [2, 'medium', 4.0, 'red'],
        [3, 'high', 2.5, 'blue'],
        [4, 'medium', 5.0, 'green']
    ], dtype=object)

    # conditional_distances needs a binary or nominal variable for its first
    # step (D'Orazio 2021, sec. 3); the package scores the ordinal one in the second.
    feature_types = {
        0: "ratio_scale_interval",
        1: "categorical_ordinal",
        2: "ratio_scale_interval",
        3: "categorical_nominal",
    }

    ordinal_mappings = {
        1: ['low', 'medium', 'high']
    }

    cfg = Config(
        feature_types=feature_types,
        data_type=DTYPE,
        categorical_ordinal_values_order=ordinal_mappings,
        categorical_ordinal_calculation_type="podani",
        scale_method="iqr",
        missing_strategy="max_dist",
        discretization="silverman",
        conditional_distances=True,
    )
    gower = Gower(cfg)
    gower.fit(data)

.. admonition:: As published
   :class: tip

   D'Orazio (2021), section 3, the two-step distance. Step one compares the binary and nominal features only. A pair
   further apart than 1 divided by their number gets the distance 1. Any other pair gets its distance on the numeric
   features alone. The paper also raises the limit when no unit passes it; the package keeps it fixed. The paper prints
   no small example of this, so the data and the results are ours.

.. code-block:: python

    import pandas as pd

    from gower_metric import Config, Gower

    df = pd.DataFrame({
        "region": ["north", "north", "south"],
        "tenure": ["owner", "tenant", "tenant"],
        "income": [10.0, 20.0, 50.0],
    })
    cfg = Config(
        feature_types={
            "region": "categorical_nominal",
            "tenure": "categorical_nominal",
            "income": "numeric",
        },
        conditional_distances=True,
    )
    gower = Gower(cfg).fit(df)

    # One of two categories differs, 1/2 <= 1/2: income alone decides, 10/40.
    print(gower(df.iloc[0], df.iloc[1]))  # 0.25
    # Both categories differ, 1 > 1/2.
    print(gower(df.iloc[0], df.iloc[2]))  # 1.0

-------------------------------------
Train / test split (without stratify)
-------------------------------------

When working with a train/test split, you fit on the training set and transform both sets separately.
Since the test set may contain values never seen during training, you should decide on a ``handle_unseen_*``
strategy up front.

.. code-block:: python

    import numpy as np
    from sklearn.model_selection import train_test_split

    from gower_metric import Config, Gower

    data = np.array([
        [25, "low", "car", True, 0],
        [30, "medium", "bus", False, 1],
        [35, "high", "car", True, 0],
        [40, "low", "train", False, 1],
        [28, "medium", "car", True, 0],
        [50, "high", "bus", False, 1],
        [22, "low", "train", True, 0],
        [45, "medium", "car", False, 1],
    ], dtype=object)

    y = np.array([0, 1, 0, 1, 0, 1, 0, 1])

    X_train, X_test, y_train, y_test = train_test_split(
        data, y, test_size=0.25, random_state=42,
    )

    cfg = Config(
        feature_types={
            0: "ratio_scale_interval",
            1: "categorical_ordinal",
            2: "categorical_nominal",
            3: "binary_symmetric",
            4: "binary_asymmetric",
        },
        categorical_ordinal_values_order={1: ["low", "medium", "high"]},
        # Unseen values in the test set will be silently mapped to NaN
        handle_unseen_categorical_nominal="missing",
        handle_unseen_categorical_ordinal="missing",
        handle_unseen_binary_symmetric="missing",
        # Numeric values outside the fitted range will be clipped silently
        out_of_range="clip",
    )

    gower = Gower(cfg).fit(X_train)

    X_train_t = gower.transform(X_train)
    X_test_t = gower.transform(X_test)

    # Both arrays are now fully numeric – ready for scikit-learn
    print(X_train_t)
    print(X_test_t)

.. tip::

   Using ``"missing"`` is the easiest option for exploratory work. For production pipelines,
   consider ``"error"`` (the default) so you're immediately alerted when something unexpected
   shows up in the data.

.. admonition:: Package extension
   :class: note

   The publications give no rule for scoring later rows with an already fitted model. The package keeps what it learned
   at ``fit()`` and applies it to them, so it also needs rules for values it has not seen.

.. code-block:: python

    import numpy as np

    from gower_metric import Config, Gower

    train = np.array([[0.0, "car"], [10.0, "bus"]], dtype=object)
    cfg = Config(
        feature_types={0: "numeric", 1: "categorical_nominal"},
        out_of_range="clip",
        handle_unseen_categorical_nominal="missing",
    )
    gower = Gower(cfg).fit(train)
    new = gower.transform(np.array([[5.0, "car"], [25.0, "car"], [5.0, "tram"]], dtype=object))
    first = gower.transform(train)[0]

    # The fitted range, 10, is used for new rows: (5/10 + 0) / 2.
    print(gower(first, new[0]))  # 0.25
    # 25 lies outside the fitted range, so its difference is clipped to 1.
    print(gower(first, new[1]))  # 0.5
    # "tram" was not seen at fit: it counts as missing, and only the number is compared.
    print(gower(first, new[2]))  # 0.5

--------------------------------
Stratified split with KNeighbors
--------------------------------

Stratified splitting preserves class proportions, which is important for imbalanced datasets.
Here's a complete example combining all Config options with scikit-learn's KNN.

.. code-block:: python

    import pandas as pd
    from sklearn.metrics import accuracy_score, classification_report
    from sklearn.model_selection import train_test_split
    from sklearn.neighbors import KNeighborsClassifier

    from gower_metric import Config, Gower

    df = pd.DataFrame({
        "age": [25, 30, 35, 40, 28, 50, 22, 45, 33, 38],
        "level": ["low", "medium", "high", "low", "medium",
                  "high", "low", "medium", "high", "low"],
        "vehicle": ["car", "bus", "car", "train", "car",
                    "bus", "train", "car", "bus", "train"],
        "married": [True, False, True, False, True,
                    False, True, False, True, False],
        "infected": [1, 0, 1, 0, 1, 0, 1, 0, 1, 0],
    })
    y = pd.Series([0, 1, 0, 1, 0, 1, 0, 1, 0, 1])

    X_train, X_test, y_train, y_test = train_test_split(
        df, y, test_size=0.3, random_state=42, stratify=y,
    )

    cfg = Config(
        feature_types={
            "age": "ratio_scale_interval",
            "level": "categorical_ordinal",
            "vehicle": "categorical_nominal",
            "married": "binary_symmetric",
            "infected": "binary_asymmetric",
        },
        categorical_ordinal_values_order={"level": ["low", "medium", "high"]},
        categorical_ordinal_calculation_type="podani",
        handle_unseen_categorical_nominal="warning",
        handle_unseen_categorical_ordinal="warning",
        handle_unseen_binary_asymmetric="warning",
        handle_unseen_binary_symmetric="warning",
        out_of_range="warning",
    )

    gower = Gower(cfg).fit(X_train)
    X_train_t = gower.transform(X_train)
    X_test_t = gower.transform(X_test)

    # "brute" compares records only. A tree, the default for a callable metric,
    # also measures from averages of rows, which Gower refuses as non-records.
    knn = KNeighborsClassifier(n_neighbors=3, metric=gower, algorithm="brute", n_jobs=-1)
    knn.fit(X_train_t, y_train)
    y_pred = knn.predict(X_test_t)

    print(f"Accuracy: {accuracy_score(y_test, y_pred):.2f}")
    print(classification_report(y_test, y_pred))

.. note::

   The ``stratify=y`` argument ensures that the class distribution in training and test sets
   mirrors the original dataset. This is particularly important when working with binary asymmetric
   features where the "positive" class may be rare.

-------------------------------------------
Degenerate fit with explicit value ordering
-------------------------------------------

Sometimes the training set only contains one of the two possible binary values – a *degenerate fit*.
Without explicit ordering, a binary symmetric feature treats the unseen value as unknown, and a binary asymmetric
one coded other than ``0``/``1`` or ``False``/``True`` is refused at ``fit()``. With ``binary_asymmetric_value_order``
or ``binary_symmetric_value_order``, Gower knows both expected values upfront:

.. admonition:: Package extension
   :class: note

   The publications give no rule for a value that appears only after the model was fitted.

.. code-block:: python

    import numpy as np

    from gower_metric import Config, Gower

    # Training set: only "No" is present
    X_train = np.array([["No"], ["No"], ["No"]], dtype=object)
    # Test set: "Yes" appears for the first time
    X_test = np.array([["Yes"], ["No"]], dtype=object)

    cfg = Config(
        feature_types={0: "binary_asymmetric"},
        binary_asymmetric_value_order={0: ["No", "Yes"]},  # No -> 0.0, Yes -> 1.0
    )

    gower = Gower(cfg).fit(X_train)
    result = gower.transform(X_test)

    # "Yes" is correctly mapped to 1.0 despite never appearing in training
    print(result)  # [[1.0], [0.0]]

.. tip::

   Explicit value ordering is especially useful in medical or survey data where you *know* both
   possible outcomes (e.g. positive/negative, yes/no) but your training sample might be skewed
   towards one of them.