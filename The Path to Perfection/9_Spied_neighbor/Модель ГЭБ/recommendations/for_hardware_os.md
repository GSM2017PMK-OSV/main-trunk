# Рекомендации для «дочки» (железо + ОС)

## Требования к окружению

| Компонент | Минимум | Рекомендуется |
|-----------|---------|---------------|
| CPU | 2 ядра | 4+ ядра (NumPy/SciPy) |
| RAM | 4 GB | 16 GB (батч-симуляции) |
| ОС | Linux x86_64 | Ubuntu 22.04 / Debian 12 |
| Python | 3.10 | 3.11+ |
| BLAS | OpenBLAS | MKL или OpenBLAS с AVX2 |

## Настройка ОС для воспроизводимости

1. **Фиксируй версии.** `pip freeze > requirements.lock` после установки.
2. **Отключи throttling CPU** при длительных симуляциях:
   ```bash
   sudo cpupower frequency-set -g performance
