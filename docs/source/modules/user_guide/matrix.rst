===============
Matrix support
===============

We also provide utility function for calculating various types of matrices. The matrix is computed in the package's C++ engine. When the engine is built with OpenMP, it splits a large matrix across threads;
their number is controlled by the ``OMP_NUM_THREADS`` environment variable.
Ctrl-C does not interrupt a matrix being computed; it takes effect once the matrix is done.

.. code-block:: python

   import numpy as np

   from gower_metric import Config, Gower
   from gower_metric.utils.matrix.distance import calculate_matrix

   data = np.array([[1, 'a'], [2, 'b'], [3, 'a'], [4, 'c']], dtype=object)

   feature_types = {
      0: "ratio_scale_interval",
      1: "categorical_nominal",
   }

   cfg = Config(
      feature_types=feature_types,
   )
   gower = Gower(cfg).fit(data)

   distance_matrix = calculate_matrix(gower, data)
   similarity_matrix = calculate_matrix(gower, data, matrix_type='similarity')

Endpoint creates a square matrix where each element (i, j) represents the distance or similarity between data points i and j. You can specify the type of matrix you want to compute using the ``matrix_type`` parameter, which can be either *distance* or *similarity*. By default, it computes the distance matrix.

----------------------
Sparse matrix support
----------------------

``calculate_matrix`` always returns a dense NumPy array. If you need a sparse matrix, for example to store a similarity matrix with many
zeros more compactly, convert the result with SciPy:

.. code-block:: python

   import numpy as np
   from scipy.sparse import coo_matrix, csc_matrix

   from gower_metric import Config, Gower
   from gower_metric.utils.matrix.distance import calculate_matrix

   data = np.array([[1, 'a'], [2, 'b'], [3, 'a'], [4, 'c']], dtype=object)

   feature_types = {
      0: "ratio_scale_interval",
      1: "categorical_nominal",
   }

   cfg = Config(
      feature_types=feature_types,
   )
   gower = Gower(cfg).fit(data)

   sparse_distance_matrix = csc_matrix(calculate_matrix(gower, data))
   sparse_similarity_matrix = coo_matrix(calculate_matrix(gower, data, matrix_type="similarity"))

SciPy's sparse formats have no ``float16``; with ``data_type=np.float16`` convert with ``.astype(np.float32)`` first.

----------------------
Custom created matrix
----------------------

User can also create matrix *by hand* and fill it with values.

.. code-block:: python

   import numpy as np

   from gower_metric import Config, Gower

   data = np.array([[1, 'a'], [2, 'b'], [3, 'a'], [4, 'c']], dtype=object)

   feature_types = {
      0: "ratio_scale_interval",
      1: "categorical_nominal",
   }

   cfg = Config(
      feature_types=feature_types,
   )
   gower = Gower(cfg).fit(data)

   matrix = np.zeros((data.shape[0], data.shape[0]))
   
   for i in range(data.shape[0]):
       for j in range(data.shape[0]):
           matrix[i, j] = gower(data[i], data[j])

This approach allows for more flexibility, as you can define your own logic for populating the matrix based on specific criteria or conditions.
For a whole matrix, ``calculate_matrix`` is faster, as it does all the work in one call to the C++ engine.