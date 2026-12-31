# Copyright (c) 2025 - 2026 the gower-metric developers
# SPDX-License-Identifier: MIT

import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path("..").resolve()))

project = "Gower-metric"
copyright = "2025 & 2026, gower-metric developers"  # noqa: A001
author = "gower-metric developers"

release = "0.1.0a1"
version = "0.1.0"

extensions = [
    "sphinx.ext.duration",
    "sphinx.ext.doctest",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.intersphinx",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.autosectionlabel",
    "sphinx_copybutton",
    "sphinx-pydantic",
    "sphinx_new_tab_link",
    "breathe",
]

# Doxygen (1.9.2 or newer) reads the C++ headers, breathe shows them.
docs_dir = Path(__file__).resolve().parent.parent
doxygen_dir = docs_dir / "build" / "doxygen"
doxygen_dir.mkdir(parents=True, exist_ok=True)
subprocess.run(["doxygen", "Doxyfile"], cwd=docs_dir, check=True)  # noqa: S607

breathe_projects = {"gower-metric": str(doxygen_dir / "xml")}
breathe_default_project = "gower-metric"

# enable google and numpy style docstrings
napoleon_google_docstring = True
napoleon_numpy_docstring = True
autosummary_generate_overviews = True

add_module_names = False

autodoc_default_options = {
    "members": True,
    "member-order": "bysource",
    "private-members": True,
    "undoc-members": True,
    "show-inheritance": True,
    "special-members": "__init__, __call__",
}

intersphinx_mapping = {
    "python": ("https://docs.python.org/3/", None),
    "sphinx": ("https://www.sphinx-doc.org/en/master/", None),
}
intersphinx_disabled_domains = ["std"]

templates_path = ["_templates"]

html_theme = "pydata_sphinx_theme"

html_theme_options = {
    "show_toc_level": 1,
    "navigation_depth": 3,
    "show_nav_level": 1,
    "collapse_navigation": False,
    "navigation_with_keys": True,
}

html_sidebars: dict[str, list[str]] = {
    "metric_description": [],
}

epub_show_urls = "footnote"
