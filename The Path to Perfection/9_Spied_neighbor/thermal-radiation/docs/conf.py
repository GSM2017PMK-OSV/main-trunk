"""Конфигурация Sphinx для thermal-radiation."""

project = "thermal-radiation"
author = "thermal-radiation contributors"
release = "0.1.0"

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
]

templates_path = ["_templates"]
exclude_patterns = ["_build"]

html_theme = "alabaster"
