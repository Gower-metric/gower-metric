=======================================
Welcome to gower-metric documentation!
=======================================

**Gower-metric** is a Python library for calculating distance or similarity for mixed-type variables
derived as the complement of the Gower's similarity coefficient.

Main features include:

- Support for mixed data types (categorical, numerical, binary)
- Easy integration with pandas DataFrames and NumPy arrays
- Customizable weighting for different variable types
- Works as a ``metric`` in SciPy and scikit-learn, and its dense matrices convert to ``scipy.sparse``
- Podani's support
- Friendly MIT License

.. note::

   This project is under active development. If you would like to contribute,
   or if you find any issues, please visit the main `repository <https://github.com/Gower-metric/gower-metric>`_ and
   submit a pull request or open an issue.

Installation, user guide, and API reference can be found in the respective sections. We also provide separate section
for describing how Gower's metric formula works and how it can be used with external libraries.

------------------------
Documentation structure
------------------------

The documentation is organized into several sections to help you get started and make the most out of the gower-metric package:

- **Installation**: Instructions on how to install the package, how to contribute to its development and how to set up the development environment.
- **User Guide**: A comprehensive guide on how to use the package, including simple and more advanced examples.
- **API Reference**: Detailed documentation of all classes, functions, and methods available in the package.
- **External API Compatibility**: Information about the package's compatibility with external libraries and frameworks, such as SciPy and Scikit-learn. In addition, we also provide comparison with R implementation and benchmark subsection.
- **Metric Description**: An in-depth explanation of Gower's metric, including the mathematical formulation and how it handles different variable types.

--------------------
Future improvements
--------------------

We understand that there are still some features missing in the current version of the package. Here are some of the planned improvements for future releases:

- Numerical pipeline optimizations.
   All computation already runs in a C++17 engine with OpenMP. We plan further speedups, among them a function for
   paired distances (row *i* of X against row *i* of Y only), with results unchanged bit for bit.
- Conditional distances support.
   Here is the problem. For now, conditional distances optimization is not being done iteratively. It compares calculated results with set, by user, threshold.
   That's it. It is possible to make it iterative, so the algorithm will keep changing the threshold until it reaches desired state. However,
   this will require more numerical speed optimizations. More on that `here <https://arxiv.org/abs/2101.02481>`_ (chapter 3).
- Advanced weights optimization techniques.
   Currently, the package supports basic weight handling methodology. We plan to implement more advanced handling, saving and loading weights to/from files.
- Kernel density estimator bandwidth selection methods.
   With ``discretization="silverman"``, the window follows D'Orazio (2021), eq. [8].
   The default ``silverman_constant`` is 1.06. The ``"knn"`` option uses a single window per column
   based on the median spacing of sorted values. We plan to add more selectors.

If you have any suggestions or would like to contribute to these improvements, please feel free to reach out.

.. toctree::
   :maxdepth: 1
   :hidden:

   installation
   user_guide
   api_reference
   compatibility
   metric_description