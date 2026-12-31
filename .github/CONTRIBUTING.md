# Contributing to gower-metric

Thanks for contributing! Please read the [Code of Conduct](CODE_OF_CONDUCT.md).

## Questions and issues

Check the [documentation](https://gower-metric.readthedocs.io/en/latest/) and
[existing issues](https://github.com/Gower-metric/gower-metric/issues) first.

- For **questions**, show what you tried and where you got stuck.
- For **bugs**, check the latest release first. Include a small example we can
  run, the expected and actual results and any traceback. Give your OS, CPU
  architecture, Python and gower-metric versions. For build errors, add the
  compiler version and build log. Leave issue labels to the maintainers.
- For **feature requests**, describe your use case and the expected behaviour.
- Report **security issues** privately using the [security policy](SECURITY.md).
  Keep sensitive information out of public issues.

## Local setup

Fork and clone the repository. Create a branch for your changes and run the
commands below from the repository root.

You need [Git](https://git-scm.com/), [uv](https://docs.astral.sh/uv/),
Python 3.11–3.15 and a C++17 compiler. OpenMP is optional. On Windows, use
clang-cl for `float16`. See the [compatibility matrix](../README.md#compatibility-matrix).

```bash
uv sync --locked
uv run --locked pre-commit install
```

[uv](https://docs.astral.sh/uv/concepts/projects/sync/) installs the project
and the `dev` group by default. Both `dev` and `r_env_tests` include `tests`.

After changing C++ code or CMake settings, rebuild the extension with
`uv sync --locked --reinstall-package gower-metric`.

> [!NOTE]
> If you're upgrading from a development build, refit on the original data and
> regenerate encoded tables. Older models may treat `NaT` and `NaN` column names as the same.

## Running tests

Run the Python and C++ tests without R.

```bash
uv run --locked pytest tests/gower_api tests/cpp
```

In a fresh checkout, you can skip installing `dev` with
`uv run --locked --no-default-groups --group tests pytest tests/gower_api tests/cpp`.

Coverage is enabled in [pyproject.toml](../pyproject.toml). The `Missing`
column lists uncovered lines. Add tests for new behaviour and keep coverage
at least as high as before.

Use [tox](https://tox.wiki/) to test one Python version or all
[configured versions](../tox.toml).
The `t` suffix denotes free-threaded Python.

```bash
uv run --locked tox -e py311
uv run --locked tox -e py311,py312,py313,py314,py315,py314t,py315t
```

### Comparisons with R

Install [R](https://www.r-project.org/) and its `cluster` and `gower` packages.
Run `uv run --locked tox -e r` or use the `r_env_tests` group directly.

```bash
uv run --locked --group r_env_tests pytest tests/r_comparison
```

## Documentation

For a new section, open an issue first. For smaller changes, open a pull request
directly. Every Sphinx build runs [Doxygen](https://www.doxygen.nl/), including
doctests and live previews. Install version 1.9.2 or newer first.

```bash
uv run --locked --group docs sphinx-build -b html docs/source docs/build/html
uv run --locked --group docs sphinx-build -b doctest docs/source docs/build/doctest
```

For a live preview, run
`uv run --locked --group docs sphinx-autobuild docs/source docs/build/html`.

## Benchmarks

Install the extra dependencies with `uv sync --locked --group benchmark`.
The [benchmark scripts](../benchmarks/scripts/) download data from OpenML.
Run `classification.py` from `benchmarks/scripts/`. It overwrites the tracked
file `benchmarks/benchmark_results/classification_results.xlsx` on completion.

## Pull requests

- Keep changes focused. For a bug fix, include a regression test. For a change
  to a formula, cite the [publication](../README.md#references) and check a
  worked example where available.
- For C++ changes or a full run of the hooks, install CMake and `clang-tidy`.
  In a fresh checkout, run `uv run --locked cmake -S . -B build -G Ninja`
  to generate `build/compile_commands.json`. If `build/` already uses
  Makefiles, omit `-G Ninja`. Only [Ninja and Makefile generators](https://cmake.org/cmake/help/latest/variable/CMAKE_EXPORT_COMPILE_COMMANDS.html)
  support this file.
- Run the tests. Check staged files with `uv run --locked pre-commit run`
  or add `--all-files` to check the whole repository. Review any changes
  made by the hooks before committing.
- Use a descriptive commit message. Start the pull request with a summary,
  then list what you added, changed and removed. Flag breaking changes.

By contributing, you confirm that you authored the entire contribution,
have the necessary rights and agree to share it under the [MIT license](../LICENSE.txt).

To join the project team, open an issue or contact a maintainer.
