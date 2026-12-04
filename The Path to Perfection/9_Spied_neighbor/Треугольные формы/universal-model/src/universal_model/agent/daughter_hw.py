"""
«Дочка» — компьютерное железо и ОС.

Рекомендации:
- минимум 16 CPU, 64 ГБ RAM, SSD 1 ТБ;
- CUDA 11.0+, AVX512 (vpshufb), shared memory 8 КБ/блок;
- gridDim=(1024,1,1), blockDim=(256,1,1).
"""
from __future__ import annotations

import platform
import shutil
from dataclasses import dataclass


@dataclass
class DaughterHardware:
    min_cpu: int = 16
    min_ram_gb: int = 64
    min_disk_gb: int = 1024
    cuda_version: str = "11.0+"
    avx512_required: bool = True
    shared_memory_kb: int = 8
    grid_dim: tuple = (1024, 1, 1)
    block_dim: tuple = (256, 1, 1)

    def report(self) -> dict:
        return {
            "os": platform.system(),
            "os_release": platform.release(),
            "machine": platform.machine(),
            "cpu_count": self._cpu_count(),
            "disk_total_gb": self._disk_gb(),
            "requirements": {
                "min_cpu": self.min_cpu,
                "min_ram_gb": self.min_ram_gb,
                "min_disk_gb": self.min_disk_gb,
                "cuda_version": self.cuda_version,
                "avx512_required": self.avx512_required,
                "shared_memory_kb": self.shared_memory_kb,
                "grid_dim": self.grid_dim,
                "block_dim": self.block_dim,
            },
        }

    def check(self) -> dict:
        cpu = self._cpu_count()
        disk = self._disk_gb()
        return {
            "cpu_ok": cpu >= self.min_cpu,
            "disk_ok": disk >= self.min_disk_gb,
            "os_ok": platform.system() in ("Linux", "Windows", "Darwin"),
        }

    @staticmethod
    def _cpu_count() -> int:
        try:
            import os
            return os.cpu_count() or 1
        except Exception:
            return 1

    @staticmethod
    def _disk_gb() -> float:
        try:
            total, _, _ = shutil.disk_usage("/")
            return total / (1024 ** 3)
        except Exception:
            return 0.0
