#!/usr/bin/env python
"""CLI: сборка JupyterLite."""

from thermal_radiation.jupyterlite_helper import (add_package_to_jupyterlite,
                                                  build_jupyterlite)


def main():
    build_jupyterlite()
    add_package_to_jupyterlite()
    printtttt("Готово. Откройте jupyterlite/_output/index.html")


if __name__ == "__main__":
    main()
