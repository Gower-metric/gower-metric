.. _metric_description:

===================
Metric Description
===================

It is key to understand how something works when using it.  
This section describes how Gower's metric formula works, in detail.

----------------------
Gower characteristics
----------------------

In 1971, Gower introduced a general similarity coefficient that encompasses several existing measures as special cases, making it adaptable to various scenarios.

Two individuals, *i* and *j*, can be compared on a variable *k* and assigned a score :math:`s_{ijk}`.  
The similarity between *i* and *j* is calculated as the weighted average of these scores across all comparisons:

.. math::

   S_{ij} = \frac{\sum_{k=1}^{p} s_{ijk}\delta_{ijk}}{\sum_{k=1}^{p} \delta_{ijk}}

Let :math:`\delta_{ijk}` represent the possibility of making a comparison. Specifically, :math:`\delta_{ijk} = 1` when variable *k* can be compared for individuals *i* and *j*, meaning no missing values exist for both.
It is 0 when either value is missing, and also when *k* is a binary asymmetric variable that is absent in both individuals
(Gower, 1971, Table 2): a shared absence is not a match, so the variable is left out of both sums for that pair.
When :math:`\delta_{ijk} = 0` for every variable, the similarity is undefined (Gower, 1971, p. 859) and the package returns NaN.

The Gower's distance can be calculated as :math:`d_{ij} = 1 - S_{ij}`,  
and the scores :math:`s_{ijk}` are defined as follows:

**Binary symmetric data:**

.. math::

   s_{ijk} = 
   \begin{cases}
   1 & \text{if } x_{ik} = x_{jk} \\
   0 & \text{otherwise}
   \end{cases}

**Binary asymmetric data:**

.. math::

   s_{ijk} = 
   \begin{cases}
   1 & \text{if } x_{ik} = x_{jk} = 1 \\
   0 & \text{otherwise}
   \end{cases}

**Ratio scale:**

.. math::

   s_{ijk} = 1 - \frac{|x_{ik} - x_{jk}|}{R_{k}}, \quad \text{where } R_k = \max(x_k) - \min(x_k)

A variable that is constant in the fitted data has :math:`R_k = 0`, so this score is not defined. Podani (1999, p. 335):
"variables with constant values are not allowed". Such a variable (numeric or ratio-scale with a single observed value,
or ordinal with a single observed category) is excluded at ``fit()`` with a ``UserWarning``, from both the numerator and
the denominator, so the result is what the coefficient gives without that column.

The exclusion is decided at ``fit()``. The column stays out of every later distance, even when the compared data vary
in it, and its values are not checked against ``out_of_range``.

**Categorical nominal:**

.. math::

   s_{ijk} =
   \begin{cases}
   1 & \text{if } x_{ik} = x_{jk} \\
   0 & \text{otherwise}
   \end{cases}

Additionally, Gower proposed the inclusion of **weights** in the similarity coefficient (1971, eq. (5)): each term of
both sums above is multiplied by a weight :math:`w_k` of variable *k*, set with ``feature_weights`` (1 by default).
Gower shows that the weighted coefficient gives a positive semi-definite similarity matrix "provided there are no
missing values and :math:`w_k \geq 0`" (p. 861). Building on that condition, the package requires every weight to be
finite and non-negative; Gower says nothing of infinite weights. A negative weight could give a distance above 1 or
below 0. Where the weights are checked is described with ``feature_weights`` on the
:ref:`configuration <configuration_class>` page.

A weight of 0 takes the variable out of both sums, so the distances are those computed without it, as long as some
variable of positive weight is left to compare. Kaufman and Rousseeuw (1990, p. 14) say the same of weighted distances:
variables that carry no information get a zero weight, which "amounts to deleting them". A column of weight 0 is not
excluded at ``fit()`` for its weight: it is read and checked as any other column, and excluded only for the reasons any
column is; this is the package's rule. ``fit()`` refuses it where it would refuse any column, for example a binary
column with more than two values. Later, an unseen category, a missing value or a value out of range in it is handled as
in any other column, so it raises or warns where the chosen strategies do. With conditional distances a variable of
weight 0 does not count in :math:`p_{cat}` either (see below).

----------------------
Metric enhancements
----------------------

In 1999 and 2021, several improvements to the original Gower's metric were proposed.  
Below are listed implemented enhancements.

**Ordinal variables**

The basic implementation of Gower’s distance does not account for ordinal variables.

*Kaufman and Rousseeuw (1990, pp. 29-31)* replace each value of an ordinal variable by its rank :math:`r_{ik}`, from 1 to
:math:`M_k`, and rescale the ranks to the range 0-1 (their eq. (20), the default
``categorical_ordinal_calculation_type="kaufman"``):

.. math::

   z_{ik} = \frac{r_{ik} - 1}{M_k - 1}

where :math:`M_k` is the highest rank. Their program DAISY ranks the values so that equal values have equal ranks and each
rank occurs at least once, for discrete and continuous variables alike (p. 31). :math:`M_k` is then the number of different
values in the data (p. 57). The variable is scored as an interval-scaled one (their eq. (26) and (27), pp. 35-36):

.. math::

   s_{ijk} = 1 - |z_{ik} - z_{jk}| = 1 - \frac{|r_{ik} - r_{jk}|}{M_k - 1}

In the package, ``categorical_ordinal_values_order`` gives the order of the levels, and ``fit()`` ranks those that occur
in the data.

**Example.** The declared order is ``["A", "B", "C", "D"]``.

.. list-table::
   :header-rows: 1
   :widths: 30 14 14 14 14

   * - Levels that occur at ``fit()``
     - Ranks
     - A–B
     - B–D
     - A–D
   * - A, B, C, D
     - 1, 2, 3, 4
     - 1/3
     - 2/3
     - 1
   * - A, B, D
     - 1, 2, 3
     - 1/2
     - 1/2
     - 1
   * - A, B, C
     - 1, 2, 3
     - 1/2
     - D is unseen
     - D is unseen

A declared level that does not occur has no effect on the distances: they are those of an order without it.
This is how the book's program works. For a discrete variable, the book's text also counts the states that do not occur.
On a scale from 1 to 5 where only 1, 2 and 5 occur, the distance between 1 and 2 is 1/4 on that reading, and 1/2 in the
program and the package. To keep the distances of the full scale, declare the variable as ``numeric`` and pass the
numbers 1 to 5: with the default ``scale_method="range"`` and no ``discretization``, this gives them when both ends of
the scale occur at ``fit()``.

With the default ``"kaufman"``, ``transform()`` of a ``categorical_ordinal`` column returns the ranks minus 1. Numbers
passed for such a column to ``calculate_matrix`` or ``Gower.__call__`` are read as these codes, so make them with
``transform()`` of the same fitted ``Gower``, not from the declared positions.

D'Orazio (2021, eq. [2]) writes the same rule with a position between 1 and :math:`C` and does not say whether categories
that do not occur are counted. The package does not count them.

The book works on one data set, so it does not say what to do with a level that first appears in later data. This part is
a package extension: such a level has no rank, so it is an unseen value, handled as
``handle_unseen_categorical_ordinal`` says (an error by default), also when it is declared. To compare records with a
declared level, fit on data that contain it. With ``categorical_ordinal_calculation_type="podani"`` every declared level
keeps its place, so later data may contain any of them; how it is scored then is the package's choice too.

*Podani (1999)* extends this with a correction for tied ranks (``categorical_ordinal_calculation_type="podani"``):

.. math::

   s_{ijk} =
   \begin{cases}
   1 & \text{if } r_{ik} = r_{jk} \\
   1 - \frac{|r_{ik} - r_{jk}| - \frac{T_{ik} - 1}{2} - \frac{T_{jk} - 1}{2}}{\max(r_k) - \min(r_k) - \frac{T_{\max,k} - 1}{2} - \frac{T_{\min,k} - 1}{2}} & \text{otherwise}
   \end{cases}

where:

- :math:`r_{ik}` – rank of attribute *k* at element *i*
- :math:`T_{ik}` – the cardinality of elements with equal rank score to element *i* at attribute *k*

**Example of calculating rankings and cardinalities:**

.. list-table::
   :header-rows: 1
   :widths: 20 10 10 10 10 10 10 10 10

   * - Variable's value
     - 1
     - 2
     - 1
     - 4
     - 1
     - 2
     - 2
     - 1
   * - Variable's rank
     - 2.5
     - 6
     - 2.5
     - 8
     - 2.5
     - 6
     - 6
     - 2.5
   * - T - rank's cardinality
     - 4
     - 3
     - 4
     - 1
     - 4
     - 3
     - 3
     - 4

**Ratio scale improvements**

**Outliers compensation**

**Problem:** Outliers in numerical variables affect their contribution to the overall dissimilarity.  
**Solution:** Replace :math:`R_k` with :math:`IQR_k`, which is the Inter-Quartile Range (:math:`P_{75\%} - P_{25\%}`),
with ``scale_method="iqr"``. D'Orazio notes that the inter-decile range could be used as well; the package does not offer it.

.. math::

   s_{ijk} = 
   \begin{cases}
   1 - \frac{|x_{ik} - x_{jk}|}{IQR_k} & \text{if } |x_{ik} - x_{jk}| < IQR_k \\
   0 & \text{otherwise}
   \end{cases}

The first and third quartiles can coincide even in a nonconstant column. Then :math:`IQR_k = 0`. Read literally, D'Orazio's
eq. [6] then scores every pair as maximally distant, equal values included. The package scores equal values as equal and
different values as maximally distant, the limit of :math:`\min(1, |x_{ik} - x_{jk}| / IQR_k)` as :math:`IQR_k \to 0`.
With ``discretization``, the first case of eq. [7] still applies, so a difference within the window :math:`h_k` scores
as equal. Silverman's window, eq. [8], is itself 0 when :math:`IQR_k = 0`, so only the ``"knn"`` window can be wider.
The paper does not discuss :math:`IQR_k = 0`.

**Categorical variables dominance reduction**

**Problem:** The Gower distance tends to treat units with the same categorical values as closer,  
giving less importance to the distance on ratio-scaled variables.  

**Solution:** Discretize the ratio-scaled variables using a non-fixed discretization scheme,  
like *Kernel Density Estimation (KDE)*.

.. math::

   d_{ijk}^{(kde)} =
   \begin{cases}
   0 & \text{if } |x_{ik} - x_{jk}| \leq h_k \\
   \frac{|x_{ik} - x_{jk}|}{g_k} & \text{if } h_k < |x_{ik} - x_{jk}| < g_k \\
   1 & \text{if } |x_{ik} - x_{jk}| \geq g_k
   \end{cases}

Where:

- :math:`g_k` – can be :math:`IQR_k` or the total range of values at position *k*
- :math:`h_k` – the window width, chosen with ``discretization``:

  - ``"silverman"``: D'Orazio's eq. [8], :math:`h_k = \frac{c}{\sqrt[5]{n}} \min(\mathrm{std}_k, \frac{IQR_k}{1.34})`,
    where :math:`c` is ``silverman_constant`` (1.06 by default; the paper also names 0.9)
  - ``"knn"`` starts with the median gap between values ``k_neighbors`` positions apart in the sorted sample.
    For :math:`n \geq 2` observed values, the default is :math:`\lfloor\sqrt{n}\rfloor` and the maximum is :math:`n - 1`.

Both methods count only observed values in :math:`n`. If :math:`h_k \geq g_k`, the first and last cases of eq. [7]
overlap. The package gives the first case priority, so a gap within the window scores zero.

To preserve possible ties after rounding, the package can widen either window. A gap just above the calculated
width can therefore score zero. For ``"silverman"``, the package allows for rounding when computing the width.
For ``"knn"``, it allows for the resolution of both the input data and ``data_type``, even when the fitted values
are exactly representable. Both methods skip the final adjustment for rounding the width to ``data_type`` if
that type stores all fitted values exactly and all gaps are multiples of :math:`1/8`.
Changing units or precision can change which pairs fall inside the window. Standardizing the data before
``fit()`` can also round previously equal gaps differently. Later records are rounded to ``data_type``
before comparison. A gap that originally equalled the fitted width can then fall outside the window.

Best-fitting bandwidth values can also be found using **Grid Search** or **Optuna**.

**The k-nearest-neighbour variant**

D'Orazio's eq. [9] replaces the window of eq. [7] by the neighbourhood of each value:

.. math::

   d_{ijk}^{(knn)} =
   \begin{cases}
   0 & \text{if } x_{jk} \text{ is one of the } k \text{ nearest neighbours of } x_{ik} \\
   \frac{|x_{ik} - x_{jk}|}{g_k} & \text{if it is not, and } |x_{ik} - x_{jk}| < g_k \\
   1 & \text{if } |x_{ik} - x_{jk}| \geq g_k
   \end{cases}

Here the window moves with :math:`x_{ik}`: it is narrow where the sample is dense and wide in the tails, and the score
need not be the same for the pair (*i*, *j*) and the pair (*j*, *i*). ``discretization="knn"`` does not implement this
formula. It fits the single width :math:`h_k` described above and applies eq. [7] with it, which keeps the distance
symmetric and independent of which other rows are compared. Depending on the sample, this global window can give
zero distance to more or fewer ordered pairs than eq. [9].

**Conditional distances**

As an alternative to the modifications above, D'Orazio (2021, section 3, p. 10) proposes a two-step approach, enabled
with ``conditional_distances=True``. It follows the "conditional distances" of official statistics (p. 3), where
distances are computed only between units sharing the same categories, which gives those categorical variables a higher
importance (p. 4).
Step one is Gower's distance on the set :math:`C` of the binary and categorical nominal variables (see below for
:math:`p_{cat}`),
step two the same distance on the set :math:`Q` of the numeric, ratio-scale and categorical ordinal variables:

.. math::

   d^{(1)}_{ij} = \frac{\sum_{k \in C} \delta_{ijk} \, w_k \, d_{ijk}}{\sum_{k \in C} \delta_{ijk} \, w_k},
   \qquad
   d^{(2)}_{ij} = \frac{\sum_{k \in Q} \delta_{ijk} \, w_k \, d_{ijk}}{\sum_{k \in Q} \delta_{ijk} \, w_k}

D'Orazio uses the unweighted form in section 3, equivalent to the default :math:`w_k = 1`. The package extends both
steps to use ``feature_weights`` as in his weighted average (eq. [5]). The final distance is

.. math::

   d_{ij} =
   \begin{cases}
   d^{(2)}_{ij} & \text{if } d^{(1)}_{ij} \leq c / p_{cat} \\
   1 & \text{otherwise}
   \end{cases}

where :math:`c` is ``conditional_distances_threshold_coeff`` (default 1). In the paper, step two is computed "only
between observations whose distance in step (1) is smaller or equal to 1/p_cat", and "for the remaining ones the
distance is set to 1, the maximum value".

In the paper :math:`p_{cat}` is the number of binary and categorical nominal variables in step one (p. 10). Section 3
works without weights (p. 8) and never meets a variable with no observed value, so leaving variables out of
:math:`p_{cat}` is the package's rule: it leaves out those excluded at ``fit()`` because they have no observed value,
and those of weight 0. Neither ever contributes to a distance, and Kaufman and Rousseeuw (1990, p. 14) treat both as
removed: a variable of only missing values "has to be removed", and a zero weight deletes a variable (see above). With
this rule the distances are those of the data without these variables. When :math:`p_{cat} \leq c`, which for the
default :math:`c = 1` means a single counted variable, the threshold is at least 1, so step one sets no pair to 1 and
each pair it can compare goes on to step two. :math:`p_{cat}` is a count, so any positive weight that ``fit()`` accepts
counts as one variable, however small. The distance can therefore jump when a weight leaves 0: with the default
:math:`c = 1`, take three nominal variables, two of weight 1 and one of weight :math:`w`, and a pair that differs on one
of weight 1 and matches on the other two. It gets its step-two distance for :math:`w = 0` (step-one distance 1/2,
threshold 1/2) and for :math:`w = 1` (1/3 against 1/3), but distance 1 for :math:`w = 10^{-4}` (just under 1/2 against
1/3). With equal weights and :math:`c = 1`, a pair compared on all of the remaining variables that differs on one of
them gets its step-two distance, as the paper describes it: "a difference in one (or two) of the selected categorical
variables" (p. 10); the "two" is the case :math:`c = 2`.

If all positive weights counted in :math:`p_{cat}` are equal, the package treats them as unit weights in step one.
It checks equality at ``fit()``, even for variables a particular pair cannot compare. With unequal weights, the pair
goes on to step two if the distance could be at or below the threshold before the weights were rounded to
``float64``. This preserves possible ties regardless of ``data_type``.

Step one is Gower's formula, in which a missing value does not contribute (D'Orazio, pp. 5-6). That is
``missing_strategy="ignore"``: the variable leaves that pair's sums, so its step-one distance is taken over fewer
variables, while :math:`p_{cat}` stays the same for every pair. ``"max_dist"``, which counts it as a full difference, is
the package's option. A shared absence of a binary asymmetric variable leaves that pair's sums under every
``missing_strategy``. With equal weights and :math:`c = 1`, a pair whose step-one sums lose a variable in either way
therefore gets distance 1 as soon as it differs on one other step-one variable. Section 3 does not discuss missing
values in step one, nor how they bear on the threshold. If every variable of a step has weight 0 or is excluded, the
step has nothing to compare and ``fit()`` refuses the model; this is the package's rule.

Ordinal variables are scored in step two. Section 3 names "binary or categorical nominal" variables for step one and
"interval or ratio scaled" ones for step two, so it places ordinal variables in neither. The package follows p. 5, where
an ordinal variable scored as Kaufman and Rousseeuw do (D'Orazio's eq. [2]) "is treated as a variable measured on a
ratio scale". Placing a ``categorical_ordinal_calculation_type="podani"`` variable there as well is the package's
extension: p. 5 says it only of Kaufman and Rousseeuw's score.

When step one has nothing to compare for a pair, or step two has nothing to compare for a pair within the threshold
(every term has :math:`\delta_{ijk} \, w_k = 0`), the fraction is 0/0 and the distance is NaN, also for a record
against itself in ``calculate_matrix``. Gower (1971, p. 859) calls the similarity undefined when
:math:`\delta_{ijk} = 0` for every character, and step one is "the Gower's formula" on its own subset of variables
(D'Orazio, p. 10). Section 3 does not discuss this case; for Gower's dissimilarity, D'Orazio calls it undefined for a
unit with every value missing and says such a unit should be discarded before the calculations (p. 6).

Step one can have nothing to compare without any missing value. A binary asymmetric variable absent in both records
has :math:`\delta_{ijk} = 0`, because a shared absence "is not taken as a match" (Gower, 1971, p. 858). If step one
holds only such variables, two records that both lack the characteristic get NaN. When a shared absence should count
as agreement, declare the variable ``binary_symmetric``, which corresponds to what Gower calls "alternatives", the
two levels of a variate treated on a par (p. 858).

The threshold stays fixed. The paper raises it to 2/p_cat "and so on" when "there are no units satisfying the
condition", which depends on the whole set of donors rather than on a single pair.

----------------------
Not implemented
----------------------

These parts of the cited publications are not in gower-metric.

- **Weights that depend on the values compared** (Gower 1971, eq. (6)). For two-level qualitative variables,
  Gower gives weight 3 to ``(-, -)`` and weight 1 to ``(-, +)`` and ``(+, -)`` in his example. The resulting similarity
  matrix is not positive semi-definite. The package uses one fixed weight per feature (eq. (5)).
- **Hierarchies of features** (Gower 1971). A secondary feature, such as wing
  colour, is compared only when both objects have the primary one, such as wings.
  Gower describes three variants; the package compares every feature on its own.
- **The population range** (Gower 1971). Gower allows R_k to be the range of the
  whole population. The package always uses the range of the data passed to ``fit``.
- **A rising threshold for conditional distances** (D'Orazio 2021). When no
  unit passes the threshold, the paper raises it step by step. The package keeps
  one threshold.
- **Per-unit nearest neighbours for the bandwidth** (D'Orazio 2021). The paper
  takes the k nearest neighbours of each unit. The package's ``knn`` option uses one
  global window instead, as an approximation.
- **The inter-decile range as a scale** (D'Orazio 2021). Only the range and the
  interquartile range are available.
- **The metric rank difference for ordinal features** (Podani 1999). Pass the
  midranks as a ``numeric`` column to get it.
- **Logarithms or ranks for ratio-scaled variables** (Kaufman and Rousseeuw
  1990). The book names at least three ways to handle a ratio-scaled variable and
  describes these: treat it as interval-scaled, take its logarithm and treat that
  as interval-scaled, or treat its values as continuous ordinal data and use their
  ranks. ``ratio_scale_interval``, with the default ``scale_method="range"``, is the
  first, which the authors do not recommend because it can distort the scale.
  For the second, take the logarithm yourself (all values must be positive) and
  pass a ``numeric`` column. For the third, write the values as text and declare
  the distinct values, sorted as numbers, as the levels of a ``categorical_ordinal``
  column with the ``kaufman`` calculation. A value not seen at ``fit`` is then
  unseen, and refused by default (``handle_unseen_categorical_ordinal``).

For ``discretization="silverman"``, the package offers only the basic rule of eq. [8].
