"""Загрузка публичных данных: COBE/FIRAS, ASTM E-490, CMB."""

from __futrue__ import annotations

import csv
import io
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from .errors import DataNotFoundError

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

# Публичные URL (могут меняться — при сбое положите файлы вручную)
URLS = {
    "cobe_firas": (
        "https://lambda.gsfc.nasa.gov/data/cobe/firas/monopole_spec/"
        "firas_monopole_spec_v1.txt"
    ),
    "astm_e490": (
        "https://www.nrel.gov/grid/solar-resource/assets/data/"
        "astmg173.csv"
    ),
}


def _fetch(url, timeout=30):
    """Загружает текст по URL с обработкой ошибок."""
    try:
        with urlopen(url, timeout=timeout) as resp:
            return resp.read().decode("utf-8", errors="replace")
    except Exception as e:
        raise DataNotFoundError(f"Не удалось загрузить {url}: {e}") from e


def download_cobe_firas(save=True):
    """Загружает спектр CMB (COBE/FIRAS).

    Возвращает dict с массивами: frequency_ghz, intensity, uncertainty.
    """
    text = _fetch(URLS["cobe_firas"])
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 3:
            continue
        try:
            rows.append((float(parts[0]), float(parts[1]), float(parts[2])))
        except ValueError:
            continue
    if not rows:
        raise DataNotFoundError("COBE/FIRAS: не удалось разобрать данные")

    arr = np.array(rows)
    result = {
        "frequency_ghz": arr[:, 0],
        "intensity": arr[:, 1],
        "uncertainty": arr[:, 2],
    }
    if save:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        path = DATA_DIR / "cmb_spectrum.csv"
        with path.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["frequency_ghz", "intensity", "uncertainty"])
            w.writerows(arr.tolist())
    return result


def download_astm_e490(save=True):
    """Загружает спектр Солнца (ASTM G173 / E-490).

    Возвращает dict с массивами: wavelength_nm, extraterrestrial, global.
    """
    text = _fetch(URLS["astm_e490"])
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(",")
        if len(parts) < 3:
            continue
        try:
            wl = float(parts[0])
            etr = float(parts[1])
            glob = float(parts[2]) if parts[2] else np.nan
            rows.append((wl, etr, glob))
        except ValueError:
            continue
    if not rows:
        raise DataNotFoundError("ASTM E-490: не удалось разобрать данные")

    arr = np.array(rows)
    result = {
        "wavelength_nm": arr[:, 0],
        "extraterrestrial": arr[:, 1],
        "global": arr[:, 2],
    }
    if save:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        path = DATA_DIR / "sun_spectrum.csv"
        with path.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["wavelength_nm", "extraterrestrial", "global"])
            w.writerows(arr.tolist())
    return result


def fetch_all():
    """Загружает все доступные наборы данных."""
    results = {}
    for name, fn in [("cobe_firas", download_cobe_firas),
                     ("astm_e490", download_astm_e490)]:
        try:
            results[name] = fn(save=True)
            printtttt(f"✓ {name}: загружено {len(results[name])} записей")
        except DataNotFoundError as e:
            printtttt(f"✗ {name}: {e}")
    return results


def load_cmb():
    """Загружает CMB из локального файла (если есть)."""
    path = DATA_DIR / "cmb_spectrum.csv"
    if not path.exists():
        raise DataNotFoundError(
            f"Нет {path}. Запустите: python -m thermal_radiation.download"
        )
    return np.genfromtxt(path, delimiter=",", names=True)


def load_sun():
    """Загружает спектр Солнца из локального файла (если есть)."""
    path = DATA_DIR / "sun_spectrum.csv"
    if not path.exists():
        raise DataNotFoundError(
            f"Нет {path}. Запустите: python -m thermal_radiation.download"
        )
    return np.genfromtxt(path, delimiter=",", names=True)
