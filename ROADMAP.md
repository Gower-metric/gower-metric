# Roadmap

What each version of gower-metric is for, up to the first full release and after it. There are no dates. Plans can change.

## 0.1.0a1: code

The first version on PyPI. Parts of the documentation still describe older code, and some example notebooks do not run.

## 0.1.0a2: bug fixes

- Fixes for the smaller bugs known in 0.1.0a1, for example in model copies, threads and input checks
- Clearer errors and warnings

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

Something missing? [Open an issue](https://github.com/Gower-metric/gower-metric/issues).
