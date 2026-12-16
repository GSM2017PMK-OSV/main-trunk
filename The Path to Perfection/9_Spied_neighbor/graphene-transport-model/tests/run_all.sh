#!/bin/bash
pytest -q tests/
python -m src.model
python viz/plot_dispersion.py
python viz/plot_conductivity.py
python viz/plot_field.py
