===========
C++ engine
===========

All distances are computed in a C++17 engine, compiled as ``gower_metric.cpp``. It is an internal layer; the public API is
the Python one. This page is generated from the C++ headers with Doxygen and Breathe.

---------------------
Native configuration
---------------------

.. doxygenfile:: gower_config.hpp

-----------------
C++ enumerations
-----------------

.. doxygenfile:: enums.hpp

------------------------
Per-feature differences
------------------------

.. doxygenfile:: numeric.hpp

.. doxygenfile:: categorical_nominal.hpp

.. doxygenfile:: categorical_ordinal.hpp

.. doxygenfile:: binary_symmetric.hpp

.. doxygenfile:: binary_asymmetric.hpp

-------------------
Matrix computation
-------------------

.. doxygenfile:: matrix.hpp
