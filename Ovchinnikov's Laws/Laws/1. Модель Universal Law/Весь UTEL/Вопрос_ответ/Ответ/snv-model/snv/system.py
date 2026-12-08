"""Слой «железо / ОС»: обнаружение ресурсов и безопасные настройки."""

import os
import platform
import time
from dataclasses import dataclass


@dataclass
class Resources:
    os_name: str
    cpu_count: int
    ram_gb: float | None
    python: str


def detect() -> Resources:
    ram = None
    try:
        import psutil

        ram = round(psutil.virtual_memory().total / 2**30, 1)
    except Exception:
        try:
            ram = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
        except (ValueError, OSError, AttributeError):
            pass
    return Resources(platform.system(), os.cpu_count() or 1, ram, platform.python_version())


def recommended_config(res: Resources | None = None, reserve_cores: int = 1) -> dict:
    """Сколько потоков и бутстрэп-повторов безопасно использовать."""
    r = res or detect()
    jobs = max(1, r.cpu_count - reserve_cores)
    boot = 30 if r.cpu_count <= 2 else 100 if r.cpu_count <= 8 else 300
    if r.ram_gb is not None and r.ram_gb < 2:
        boot, jobs = min(boot, 20), 1
    return {"n_jobs": jobs, "bootstrap_B": boot, "os": r.os_name}


def benchmark(fn, *args, repeat: int = 3) -> float:
    """Среднее время вызова в секундах."""
    t = []
    for _ in range(repeat):
        s = time.perf_counter()
        fn(*args)
        t.append(time.perf_counter() - s)
    return sum(t) / len(t)
