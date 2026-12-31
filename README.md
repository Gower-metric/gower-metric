# Gower-metric <!-- omit in toc -->

Welcome to the Gower-metric library! This library provides an implementation of Gower's distance metric, which is particularly useful for calculating distances between samples with mixed data types.

<!-- omit in toc -->
## Table of Contents

- [Introduction](#introduction)
- [Compatibility matrix](#compatibility-matrix)
- [Documentation](#documentation)
- [Installation](#installation)
- [Quick start](#quick-start)
  - [Original data](#original-data)
  - [Transformation](#transformation)
  - [Matrices and threads](#matrices-and-threads)
  - [Examples](#examples)
- [Contribution](#contribution)
- [History](#history)
- [Citation](#citation)
- [References](#references)
  - [Further reading](#further-reading)

## Introduction

Distance quantifies how far apart two objects are and is synonymous with dissimilarity. Calculating distance between individuals or groups is essential in fields like biology, psychology, ecology, medical diagnosis, and agriculture. It also underpins statistical methods like discriminant analysis, classification, and clustering, as well as machine learning algorithms such as k-nearest neighbor (supervised learning) and k-means clustering (unsupervised learning).

Euclidean distance is the standard measure for continuous variables, while the simple matching coefficient is common for categorical ones. However, real-world data often combines continuous and categorical variables (mixed data). Although extensive research exists for either continuous or categorical data, mixed data poses challenges. Researchers often either treat categorical data as continuous or transform continuous data into categorical, both of which can result in information loss.

To preserve data integrity, tailored formulas for mixed data types are necessary and one of them is Gower's similarity.

Implementation of Gower's Metric in Python.

## Compatibility matrix

| | Python 3.11 | Python 3.12 | Python 3.13 | Python 3.13t<sup>1)</sup> | Python 3.14 | Python 3.14t | Python 3.15 | Python 3.15t |
|:---:|:-----------:|:-----------:|:-----------:|:-----------:|:-----------:|:-----------:|:-----------:|:-----------:|
| Linux | ✅ | ✅ | ✅ | ❌ | ✅ | ✅ | ✅ | ✅ |
| Windows | ✅ | ✅ | ✅ | ❌ | ✅ | ✅ | ✅ | ✅ |
| macOS | ✅ | ✅ | ✅ | ❌ | ✅ | ✅ | ✅ | ✅ |

<sup>1)</sup> No wheels: [cibuildwheel v4.0.0](https://cibuildwheel.pypa.io/en/stable/changelog/#v400) removed the experimental free-threaded CPython 3.13 builds. Free-threaded CPython 3.14t and 3.15t are supported.

Wheels are built for x86-64 and ARM64: Linux with glibc 2.28 or newer, macOS 11 or newer and Windows. On ARM Macs, scikit-learn's own wheels need macOS 12.

Supported and tested numerical scalar types:

| Data type | Linux | macOS | Windows |
|:---:|:---:|:---:|:---:|
| `numpy.float16` | ✅ | ✅ | ✅<sup>2)</sup> |
| `numpy.float32` | ✅ | ✅ | ✅ |
| `numpy.float64` | ✅ | ✅ | ✅ |

Legend: ✅ - supported and tested, ❌ - not supported

<sup>2)</sup> The Windows wheels are built with clang-cl. MSVC has no `_Float16`, so if you build from source with it, `data_type=numpy.float16` raises `NotImplementedError`. Use `numpy.float32` or `numpy.float64` then.

## Documentation

Documentation is available [here](https://gower-metric.readthedocs.io/en/latest/).

## Installation

Install the package with pip:

```bash
pip install gower-metric
```

or with uv:

```bash
uv add gower-metric
```

Where no prebuilt wheel matches your platform, the package is built from source, which needs a C++17 compiler. OpenMP is optional: without it, matrices are computed on one thread.

In a process created with `fork()` after the parent computed a matrix on several threads, matrices are computed on one thread, in that process and in the processes it forks later, because the parent's OpenMP threads do not exist there. The results are the same. To keep worker processes multithreaded, start them with `forkserver` (the Linux default since Python 3.14) or `spawn`.

## Quick start

Fit the model on the training data. You can compare the original records directly or encode them once with `transform`.

### Original data

Each row is a record. The example uses two measurements and one nominal feature.
```python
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
gower = Gower(cfg).fit(data)
```

Compare the first two records. Each argument can be a vector or a single row of shape `(1, n_features)`.
```python
distance = gower(data[0], data[1])
```

### Transformation

We also provide a way to transform original data into its numerical representation. It can be very useful when working with external libraries, 
such as scikit-learn and scipy. More about how to use them with gower-metric can be found within [examples](https://github.com/Gower-metric/gower-metric/tree/main/examples) folder and documentation.

```python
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

gower = Gower(cfg).fit(data)
```

Now here is a difference. You can call `transform` method on class object as follows:

```python
transformed_data = gower.transform(data)
```

Under the hood, we map and convert all non-numerical values into numerical representation. With that in mind, all components calculated during fitting stage are being adjusted to transformed data and later used during distance calculation.

Calculating distance between two samples is the same:

```python
distance = gower(transformed_data[0], transformed_data[1])
```

Why should you use transformed data? The main reason is compatibility with external libraries, that does not support gower metric natively and
require only numerical input data.

### Matrices and threads

To calculate the distance matrix, use `calculate_matrix`. You can also pass a second dataset or a single row as `Y`.

```python
from gower_metric.utils.matrix.distance import calculate_matrix

out = np.empty((len(data), 2), dtype=np.float32)
calculate_matrix(gower, data, Y=data[:2], out=out)
```

We recommend matching `out.dtype` to `gower.data_type` to avoid extra rounding.

You can share a fitted `Gower` instance across threads. Wait for all calls to finish before changing the data, settings or fit.
If you use `out`, keep it separate from the inputs and other calls, including when using memory-mapped files.

### Examples

Besides above description and documentation, we provide easy to copy-paste jupyter notebooks under the [examples](https://github.com/Gower-metric/gower-metric/tree/main/examples) folder.

## Contribution

Please refer to the [CONTRIBUTING](https://github.com/Gower-metric/gower-metric/blob/main/.github/CONTRIBUTING.md) file.

## History

Project started in 2023 as a project at AGH University of Krakow [Computer Science](https://www.informatyka.agh.edu.pl/en/) faculty. Within 2024-2026 it has been transformed into an open source library.

## Citation

If you use gower-metric in your research, please cite it using [CITATION.cff](https://github.com/Gower-metric/gower-metric/blob/main/CITATION.cff).

## References

- Gower, J. C. (1971). [A General Coefficient of Similarity and Some of Its Properties](https://doi.org/10.2307/2528823).
- Kaufman, L. & Rousseeuw, P. J. (1990). [Finding Groups in Data: An Introduction to Cluster Analysis](https://doi.org/10.1002/9780470316801).
- Podani, J. (1999). [Extending Gower's General Coefficient of Similarity to Ordinal Characters](https://doi.org/10.2307/1224438).
- D'Orazio, M. (2021). [Distances with Mixed-Type Variables, Some Modified Gower's Coefficients](https://arxiv.org/abs/2101.02481).

### Further reading

- Loftsgaarden, D. O. & Quesenberry, C. P. (1965). [A Nonparametric Estimate of a Multivariate Density Function](https://doi.org/10.1214/aoms/1177700079).
- Silverman, B. W. (1986). [Density Estimation for Statistics and Data Analysis](https://ned.ipac.caltech.edu/level5/March02/Silverman/Silver_contents.html) (Chapters 1–2).
- Struyf, A., Hubert, M. & Rousseeuw, P. J. (1997). [Clustering in an Object-Oriented Environment](https://www.jstatsoft.org/article/view/v001i04).
