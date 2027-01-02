# Python gower-metric Changelog

## [Unreleased]

### Added

- Added citation instructions to the README.
- Added project rules for coding agents.

### Changed

- Clarified feature orders, missing values and matrix output in API docstrings.
- Range errors and warnings now show the input and model bounds.
- Missing value errors now show the first affected position after encoding.
- Clarified messages for constant columns, binary codes and ordinal labels.
- Updated copyright notices to 2027 and synced source headers with `LICENSE.txt`.
- Updated the matrix example and references.
- Clarified setup, testing and documentation builds.
- Simplified dependency groups and removed unused development tools.
- Updated the roadmap with opt-in per-point kNN and adaptive thresholds.

### Fixed

- Validate edited binary pairs and check ordinal orders only when active.
- Exclude `CLAUDE.md` from the sdist and check for the stub used without float16.
- Fix runtime type hints and type checks with newer NumPy versions.
- Recheck edited settings and active ordinal orders on each `fit`.
- Reject overlapping or unverifiable `mmap` buffers before writing to `out`.
- Keep shared `memoryview` inputs valid during concurrent reads without the GIL.
- Fixed Pyright errors in input handling and native configuration.
- Round decimal, fractional and text inputs directly to float32.
- Reject `out` buffers with masked entries or memory shared with their own mask.
- Sort mixed time units exactly and reject unseen durations after fitting numeric labels.
- Match scaled NumPy time labels across inputs and keep durations distinct from numbers.
- Round whole `Decimal` values like integers and reject overflowing ranges and IQRs.
- Treat `np.ma.masked` as missing in NumPy arrays, DataFrames and single query rows.
- `fit` raises `PrecisionLossError` when rounding erases all variation in dates, durations or decimals.
- Preserved time units for dates and durations outside Python's range.
- Fixed `max_dist` for shared rows passed as vectors, one-row tables or memoryviews.
- Fixed transform and memoryview types, runtime hints and typing without float16.
- Fixed the README table of contents.
- Included `pytest-cov` in the `r_env_tests` group.

## [v0.1.0a1] - 2026-12-31
- Initial release of the gower-metric package
