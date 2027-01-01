.. _configuration_class:

====================
Configuration Class
====================

Due to the Gower's algorithm idea, we have to provide additional information about used data. The ONLY required parameter is called
``feature_types``, which is a dictionary that maps each feature index (column index or column name) to its corresponding type.

-----------
Data types
-----------

Why should I care about it? One could assume that there should be some kind of automatic detection of data types. Well, yes and no.
Automatic detection is being applied to scipy and scikit-learn libraries, but it is limited to a subset of data types. Numerical and
categorical nominal data can be detected automatically, but that's about it. Thus, we provide a more extensive capability to specify data types
manually. Below is the list of supported categories:

- ``categorical_nominal`` – categorical data without any order or ranking among values. E.g., colors, names, etc.
- ``categorical_ordinal`` – categorical data with order or ranking among values. E.g., ratings (bad, average, good), education levels (low, medium, high), etc.
- ``binary_symmetric`` – binary data where both outcomes are equally important. E.g., gender (male/female), yes/no questions, etc.
- ``binary_asymmetric`` – binary data where one outcome is more significant than the other. E.g., presence/absence of a disease, success/failure of a test, etc.
- ``ratio_scale_interval`` – numerical data with a true zero point and equal intervals between values. E.g., height, weight, age, etc.
- ``numeric`` – general numerical data that can be treated as continuous values. E.g., temperature, income, etc.

Code examples can be found in the next section.

-------------------
Other parameters
-------------------

All parameters listed below are optional. If not provided, default values will be used. However, please note that
some of these configuration flags depend on one another. It will be clearly indicated in the description of each parameter.
A keyword that ``Config`` does not have is refused with a ``ValidationError`` naming it, so a misspelt parameter is never dropped silently.

- ``feature_weights (dict[int | str, float] | str | None)`` - Set weights by column position or DataFrame column name,
  for example ``{0: 2.0}`` or ``{"age": 2.0}``. Each key must identify one column, and each column can have only one weight.
  If you refit on a DataFrame with reordered columns, a position still refers to that position.
  A name follows the column to its new position.
  Unspecified weights default to 1. With ``None`` or ``"uniform"``, all weights are 1.
  Weights must be finite and non-negative. This is the package's rule, built on Gower (1971), whose weighted coefficient
  gives a positive semi-definite similarity matrix for :math:`w_k \geq 0` when no value is missing. ``Config`` refuses
  any other weight. ``Gower(config)`` checks the configuration again at construction, and ``fit()`` checks the
  weights on the model. A weight of 0
  leaves the feature out of the distances, which are then those computed without it as long as some feature of positive
  weight is left to compare; the column is still read and checked. See the
  :ref:`metric description <metric_description>` page, also for conditional distances.
- ``data_type (type[np.floating] | None)`` - Optional flag to determine the data type used during all calculations (and returned). If omitted, defaults to np.float32.
  With ``np.float16`` the sums inside each distance run in float32 and the result is rounded to float16 once, as NumPy and PyTorch do for half precision.
  ``data_type`` is also the precision of the arithmetic: values are rounded to it before their differences are taken. A numeric column whose values are large
  compared with its scale loses accuracy that way. For example, epoch seconds spanning one hour are stored in steps of 128 in float32, so a single
  score can be off by about 3.6% of its range. Use ``np.float64`` for such columns.
  If rounding makes distinct integers, dates, durations or ``Decimal`` values in a column all equal,
  ``fit`` raises ``PrecisionLossError`` (a ``ValueError``). Subtract a common offset before conversion.
- ``scale_method (str)`` - Method used for scaling numerical features. Possible values are `range` and `iqr`. Defaults to `range`. If `range` is selected, numerical features will be scaled to the [0, 1] range. If `iqr` is selected, numerical features will be scaled using the interquartile range (IQR) method.
- ``discretization (str | None)`` - With ``None`` (default), no window is used. Otherwise, differences within the fitted
  window count as zero for numeric and ratio-scale features. ``"silverman"`` uses eq. [8] in
  `D'Orazio (2021) <https://arxiv.org/pdf/2101.02481>`_. The package bases ``"knn"`` on a median gap for the whole column.
  See the :ref:`metric description <metric_description>`
  for both rules and how rounding affects the window.
- ``silverman_constant (float)`` - Positive, finite multiplier for ``"silverman"``. The default is ``1.06``.
- ``missing_strategy (str)`` - With ``"ignore"`` (default), a missing value leaves the feature out of that pair's distance.
  With ``"raise_error"``, a missing value in a feature the model reads raises a ``ValueError`` during distance calculation.
  With ``"max_dist"``, the package counts a missing value on either side as a difference of 1, even if both are missing.
  A shared absence in a ``binary_asymmetric`` feature still drops out (Gower, 1971, Table 2).

  A record's distance to itself is zero (Kaufman and Rousseeuw, 1990) whenever defined. For a NumPy row ``x``,
  ``gower(x, x)`` and the diagonal of ``calculate_matrix(gower, X)`` follow this rule even with ``"max_dist"``.
  A copy counts as a separate record, so ``gower(x, x.copy())`` can be positive. If a required step has no comparable
  feature of positive weight, the distance is undefined and the package returns ``NaN``.
- ``categorical_ordinal_values_order (dict[int | str, list[str]] | None)`` - Required field when using `categorical_ordinal` feature type. It is a dictionary where keys are either column indices (int) or column names (str),
  and values are lists of strings representing the ordered categories for that feature. For example, if you have an ordinal feature representing education levels with categories "low", "medium", and "high", you would specify it as follows:
  ``{0: ['low', 'medium', 'high']}``. If not provided, an error will be raised when `categorical_ordinal` feature type is used.
- ``categorical_ordinal_calculation_type (str)`` - Option to choose the calculation method for `categorical_ordinal` features. Possible values are `kaufman` and `podani`. Defaults to `kaufman`. More detailed description can be found `here <https://www.researchgate.net/publication/271789313_Extending_Gower%27s_General_Coefficient_of_Similarity_to_Ordinal_Characters>`_.
  With `kaufman`, only the levels that occur in the fitted data are ranked, in the order of ``categorical_ordinal_values_order``;
  the :ref:`metric description <metric_description>` page shows this with an example.
- ``k_neighbors (int | None)`` - For ``"knn"``, take gaps between observations :math:`k` positions apart in sorted order.
  Supply a positive integer. With ``None`` (default), :math:`k = \lfloor\sqrt{n}\rfloor` for :math:`n` observed values.
  For :math:`n \geq 2`, the package caps :math:`k` at :math:`n - 1` in each column.
- ``conditional_distances (bool)`` - If set to `True`, the two-step approach of D'Orazio (2021, section 3, p. 10) is used, a blocking strategy
  from statistical matching. Step one computes Gower's distance on the binary and categorical nominal variables only. If it exceeds the
  threshold set by ``conditional_distances_threshold_coeff``, the final distance is 1; otherwise it is Gower's distance on the numeric,
  ratio-scale and categorical ordinal variables (step two). Ordinal variables are in step two because, on p. 5, an ordinal variable scored by
  Kaufman and Rousseeuw's formula (D'Orazio's eq. [2]) "is treated as a variable measured on a ratio scale"; section 3 itself does not
  mention them. ``Config`` refuses the option unless each step has at least one variable. Defaults to `False`. The formulas are on the
  :ref:`metric description <metric_description>` page. For more context, refer to
  `references year 2021 -> chapter 3 <https://arxiv.org/abs/2101.02481>`_.
- ``conditional_distances_threshold_coeff (int)`` - Numerator :math:`c` of the step-one threshold :math:`c / p_{cat}`, where :math:`p_{cat}`
  is the number of binary and categorical nominal variables (D'Orazio 2021, section 3: "smaller or equal to 1/p_cat", then "2/p_cat and so
  on"). The package leaves out variables excluded at ``fit()`` and those of weight 0. The threshold stays fixed.
  :math:`c` defaults to 1 and must be at least 1. Possible ties due to rounding of unequal weights go to step two.
- ``out_of_range (str)`` - Strategy for handling numeric and ratio-scale values that fall outside the range observed during ``fit()``. Possible values are ``"clip"`` (silently clip normalized distances to [0, 1]), ``"warning"`` (emit a ``UserWarning`` listing offending columns and clip), or ``"error"`` (default, raise a ``ValueError``). This applies to both ``transform()`` and pairwise distance calculations (``__call__``).
- ``skip_out_of_range_validation (StrictBool)`` - Determine whether to skip validation of out-of-range values. Setting to ``True`` might
    decrease overall computational cost, however it is not recommended without great care and solid data preprocessing. Default to ``False`` if omitted.

----------------------------
Handling unseen values
----------------------------

When working with a train/test split, it's common for the test set to contain values that were never seen during training.
For features kept by ``fit()``, the ``handle_unseen_*`` parameters control what happens in that situation.
All of them accept the same three strategies:

- ``"error"`` (default) – raise a ``ValueError`` when an unseen value is encountered. This is the safest option and forces you to deal with the issue explicitly.
- ``"warning"`` – map the unseen value to ``NaN`` and emit a ``UserWarning``.
- ``"missing"`` – silently map it to ``NaN`` without any warning. Handy when you already know unseen values are expected and acceptable.

Each feature type has its own toggle:

- ``handle_unseen_binary_asymmetric (str)`` - Applies after ``fit()``, even with an explicit order. The default is ``"error"``.
  Both ``"warning"`` and ``"missing"`` treat values outside the two allowed states as missing.
- ``handle_unseen_binary_symmetric (str)`` - Strategy for handling unseen values in binary symmetric features. Defaults to ``"error"``.
- ``handle_unseen_categorical_nominal (str)`` - Strategy for handling unseen values in categorical nominal features. Defaults to ``"error"``.
- ``handle_unseen_categorical_ordinal (str)`` - Strategy for handling unseen values in categorical ordinal features. Defaults to ``"error"``.
  With `kaufman`, a declared level that does not occur in the fitted data is unseen too; the :ref:`metric description <metric_description>` page says why.

.. code-block:: python

   from gower_metric import Config, Gower

   cfg = Config(
       feature_types={0: "binary_asymmetric", 1: "categorical_nominal"},
       handle_unseen_binary_asymmetric="warning",
       handle_unseen_categorical_nominal="missing",
   )

----------------------------
Binary value ordering
----------------------------

You can declare both states even when only one occurs in the training data. Each entry maps a column index or name
to two distinct values. During ``fit()``, any other nonmissing value raises a ``ValueError``. Two text labels are coded
0 and 1 in the declared order. Two integer labels such as ``[10, 20]`` keep their own codes.

- ``binary_asymmetric_value_order (dict[int | str, list[Any]] | None)`` - Give ``[absent, present]``.
  With ``None`` (default), use 0/1 or False/True. Both states are recognized, with 1 or True meaning present.
- ``binary_symmetric_value_order (dict[int | str, list[Any]] | None)`` - With ``None`` (default), ``fit()`` learns the
  observed states and sorts them. Both states count equally.

.. code-block:: python

   cfg = Config(
       feature_types={0: "binary_asymmetric"},
       binary_asymmetric_value_order={0: ["No", "Yes"]},
   )

-------------------------------
Out-of-range numeric values
-------------------------------

When you fit on a training set and then transform or compute distances on new data, numeric and ratio-scale
features may contain values outside the range seen during ``fit()``. By default, Gower raises a ``ValueError``;
it can instead clip normalized distances to [0, 1].

Clipping is this package's choice, not Gower's. Gower (1971) keeps
:math:`s_{ijk} \in [0, 1]` by requiring :math:`R_k` to be at least the sample range
(Appendix, p. 869) rather than by truncating, so a value outside the fitted range is
a case he excludes by assumption. Clipping is the pragmatic alternative for a fitted
model applied to new data, but it does mean that two pairs differing by very
different amounts beyond the range both report a distance of 1.

The ``out_of_range`` parameter lets you control this behavior:

- ``"error"`` – (default) raise a ``ValueError`` so you can investigate before proceeding.
- ``"warning"`` – emit a ``UserWarning`` listing each offending column with its actual and fitted range, then clip.
- ``"clip"`` – silently clip without any notification.

.. code-block:: python

   import numpy as np
   from gower_metric import Config, Gower

   X_train = np.array([[1.0], [5.0]], dtype=object)
   X_test = np.array([[10.0]], dtype=object)  # outside [1, 5]

   # Default: raise an error
   cfg = Config(
       feature_types={0: "numeric"},
   )
   gower = Gower(cfg).fit(X_train)
   gower.transform(X_test)  # raises ValueError

   # Warn, then clip
   cfg_warn = Config(
       feature_types={0: "numeric"},
       out_of_range="warning",
   )
   gower_warn = Gower(cfg_warn).fit(X_train)
   gower_warn.transform(X_test)  # UserWarning: Out-of-range values detected ...

   # Silent: no warning, just clip
   cfg_silent = Config(
       feature_types={0: "numeric"},
       out_of_range="clip",
   )
   gower_silent = Gower(cfg_silent).fit(X_train)
   gower_silent.transform(X_test)  # no output, distances clipped to [0, 1]