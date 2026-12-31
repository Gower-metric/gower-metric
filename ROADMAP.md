# Roadmap

What each version of gower-metric is for, up to the first full release and after it. There are no dates. Plans can change.

## 0.1.0a1: code

The first version on PyPI. Parts of the documentation still describe older code, and some example notebooks do not run.

## 0.1.0a2: messages and docstrings

- Clearer errors and warnings
- Docstrings and type hints that match the code

## 0.1.0a3: scikit-learn and unseen categories

- A transformer that gives Gower distances to the rows it was fitted on, for scikit-learn pipelines, cross-validation and grid search with `metric="precomputed"`
- An option to count a nominal category not seen in `fit` as different from every category seen there

## 0.1.0b1: documentation

- A user guide and an API reference that match the code
- Examples and notebooks that all run
- A list of known limitations, and of what the publications describe but the package does not do

From this version to 0.1.0, the public API changes only if a bug forces it.

## 0.1.0rc1: benchmarks and tooling

- New benchmarks of the C++ engine
- Type checking with [ty](https://github.com/astral-sh/ty) instead of mypy

Between this version and 0.1.0, only bug fixes.

## 0.1.0: first full release

The last release candidate becomes 0.1.0 once it has no known serious bugs.

## 0.2.0: per-point kNN

- Add a separate option to find each point's exact k nearest neighbours for each numeric or ratio-scale feature ([D'Orazio 2021, eq. 9](https://arxiv.org/pdf/2101.02481#page=9))

## Later releases

- For conditional distances, start at `1 / p_cat` and automatically raise the threshold to `2 / p_cat`, then `3 / p_cat` and so on if no candidate qualifies ([D'Orazio 2021, p. 10](https://arxiv.org/pdf/2101.02481#page=10))

Something missing? [Open an issue](https://github.com/Gower-metric/gower-metric/issues).
