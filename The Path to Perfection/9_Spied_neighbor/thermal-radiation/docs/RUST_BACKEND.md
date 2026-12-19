# Rust-бэкенд (PyO3)

## Зачем
Формула Планка на миллионах точек — NumPy хорош, но Rust быстрее
на 2–5× за счёт отсутствия накладных расходов Python.

## Сборка
```bash
cd rust
pip install maturin
maturin develop --release
