============
Quick Start
============

Package provides functionality to calculate Gower's distance or similarity between two data points.
It supports different types of features, as follows:

-   categorical_nominal
-   categorical_ordinal
-   binary_symmetric
-   binary_asymmetric
-   ratio_scale_interval
-   numeric

.. important::
   
   It is crucial to not be mistaken here! The keys of the dictionary must correspond to the indices of the columns in your dataset,
   and the values must accurately represent the type of data in each column. This ensures that the Gower's metric is calculated
   correctly based on the nature of each feature.

------------------
Import the module
------------------

In order to import class module, you might import it as follows:

.. code-block:: python

   from gower_metric import Config, Gower

---------------------
Using ``fit`` method
---------------------

To calculate Gower's distance, you first need to initialize the feature types dictionary and fit the model to your data.
It is only required variable to call class Gower. Any possible errors might arise from incorrect feature types dictionary.
Let's assume we imported the class as shown above and we have the following data:

.. code-block:: python

   import numpy as np
   
   from gower_metric import Config, Gower
   
   data = np.array([[1], [4], [7]], dtype=float)
   f_types = {0: "ratio_scale_interval"}
   
   cfg = Config(
      feature_types=f_types,
   )
   gower = Gower(cfg).fit(data)

As you can see, we initialized the feature types dictionary and created an instance of Gower class. After that, we called the ``fit`` method with our data.
We can easily use pd.DataFrame as input data as well.

-----------------------------
Check if the model is fitted
-----------------------------

To check whether a Gower instance has already been fitted, use the ``is_fitted`` property.

.. code-block:: python

   gower.is_fitted

----------------------
What is Config class?
----------------------

Config class is being used to pass any configuration parameters into Gower instance. The only one required field is ``feature_types``, which
indicates the type of each feature in the dataset. Other parameters are optional. Long story short, ``feature_types`` is a dictionary
where keys are either ``int`` or ``str`` (column indices or names respectively) and values are ``str`` type. Any misnaming or
incorrect specification will lead to an error or calculation mismatch. Example below.

.. code-block:: python

   f_types = {
      0: "categorical_nominal",
      1: "binary_symmetric",
      2: "ratio_scale_interval",
   }

   cfg = Config(
      feature_types=f_types,
   )

For more detailed specification of Config class, please refer to next subsection. If you would like to see mathematical explanation
regarding Gower's metric, you can check the :ref:`metric description <metric_description>` page.

--------------------------------
Should I do data preprocessing?
--------------------------------

Yes, you should. For instance, missing values should be anything detectable by Python's ``math.isnan`` function, pandas' ``pd.isna`` or NumPy's ``np.isnan``.
For example, if you have some ``?`` values in your dataset, you should replace them with ``np.nan``.

------------------------------------------------------
Can I use one model from several threads or processes?
------------------------------------------------------

Yes, once it is fitted. A fitted ``Gower`` can be shared by threads, as scikit-learn does with ``n_jobs``, free-threaded Python included,
and it can be pickled to worker processes, as joblib does. Three rules apply:

- Call ``fit`` before sharing the model, and do not fit it while another thread is using it.
- Treat the settings as fixed after ``fit``: to change one, build a new ``Config`` and fit again.
- Do not share a ``CppConfigData`` from the low-level ``gower_metric.cpp`` module between threads.
  If you compute with a low-level ``CppConfig`` directly, a custom ``warnings.showwarning`` or logging handler must not
  compute with that same object: the warning is emitted while the object is locked, so this can deadlock.

``fork`` does not copy OpenMP's threads, so a process forked after the engine computed a large matrix in parallel computes its own matrices on one thread, and so do the processes it forks later.
The results are the same, only slower. ``fork`` is the default start method of ``multiprocessing`` on Linux before Python 3.14.
Workers started with ``spawn`` or ``forkserver`` (the Linux default since Python 3.14), and joblib's default ``loky`` backend, keep the parallel engine.

.. toctree::
   :maxdepth: 1
   :hidden:

   config