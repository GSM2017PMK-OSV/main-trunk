# Рекомендации для «сыночка» (AI-агент)

- Вход: N, p, target.
- Выход: ID, Δk, f_required, P_attack, warning.
- Проверка: P_attack ≤ target.
- При Δk < 0 — предупреждать о «человеческом усилии».

# Рекомендации для «дочки» (железо/ОС)

- Минимум: 16 CPU, 64 ГБ RAM, SSD 1 ТБ.
- CUDA 11.0+, AVX512 (`vpshufb`), shared memory 8 КБ/блок.
- gridDim=(1024,1,1), blockDim=(256,1,1).
- Без оптимизаций скорость падает на ~90%.
- Проверка: `DaughterHardware().check()`.
