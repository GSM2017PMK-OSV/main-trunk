# Thermal Radiation — от Вина и Планка к квантовому пределу

Учебный и вычислительный репозиторий по тепловому излучению абсолютно чёрного тела.

## Что внутри

- **Формула Планка** (по частоте и длине волны)
- **Закон Вина** (коротковолновый предел + закон смещения)
- **Закон Рэлея—Джинса** (длинноволновый предел)
- **Закон Стефана—Больцмана** (полная светимость)
- **Принцип соответствия**: проверка перехода Планк → классика при `hν ≪ kT`
- **Визуализация** спектров, пределов и ультрафиолетовой катастрофы
- **Тесты** (pytest) на численную корректность
- **Документация для AI-агентов** по постоянному улучшению

## Установка

```bash
git clone <your-repo-url>
cd thermal-radiation
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
# thermal-radiation

[![PyPI](https://img.shields.io/pypi/v/thermal-radiation.svg)](https://pypi.org/project/thermal-radiation/)
[![Python](https://img.shields.io/pypi/pyversions/thermal-radiation.svg)](https://pypi.org/project/thermal-radiation/)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![CI](https://github.com/your-org/thermal-radiation/actions/workflows/ci.yml/badge.svg)](https://github.com/your-org/thermal-radiation/actions/workflows/ci.yml)
[![Coverage](https://img.shields.io/badge/coverage-%E2%89%A585%25-brightgreen.svg)](https://github.com/your-org/thermal-radiation/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-Sphinx-blue.svg)](https://your-org.github.io/thermal-radiation/)
[![Book](https://img.shields.io/badge/book-Jupyter%20Book-orange.svg)](https://your-org.github.io/thermal-radiation/book/)
[![conda-forge](https://img.shields.io/conda/vn/conda-forge/thermal-radiation.svg)](https://anaconda.org/conda-forge/thermal-radiation)
[![crates.io](https://img.shields.io/crates/v/thermal_radiation.svg)](https://crates.io/crates/thermal_radiation)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.REPLACE.svg)](https://doi.org/10.5281/zenodo.REPLACE)

**Thermal black-body radiation: Wien → Rayleigh-Jeans → Planck → quantum limit**

Воспроизводимая, тестируемая и расширяемая реализация теплового излучения
абсолютно чёрного тела — от классических пределов до квантовой оптики,
космологии и переноса излучения.

- [thermal-radiation](https://github.com/your-org/thermal-radiation) — Тепловое излучение: Планк, Вин, Рэлей—Джинс, квантовый предел. Python, Rust, Julia, WASM, WebGPU.
[![Version](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/your-org/thermal-radiation/main/shields/version.json)](https://github.com/your-org/thermal-radiation/releases)
[![DOI](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/your-org/thermal-radiation/main/shields/doi.json)](https://doi.org/10.5281/zenodo.REPLACE)
[![Croissant](https://img.shields.io/badge/croissant-valid-brightgreen.svg)](data/croissant.json)

[![Awesome](https://awesome.re/badge.svg)](https://awesome.re)

## Установка

```bash
pip install thermal-radiation
# или
conda install -c conda-forge thermal-radiation
