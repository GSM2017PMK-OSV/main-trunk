# WebGPU-визуализация

## Что это
Спектр Планка, вычисляемый на GPU в браузере через WebGPU и WGSL-шейдер.
Миллионы пикселей в реальном времени.

## Запуск
```bash
cd webgpu
python -m http.server 8000
# открыть http://localhost:8000

Требования

· Chrome 113+ / Edge 113+ / Safari 16.4+ (WebGPU).
· Firefox — через флаги.

Как работает

1. Шейдер shader.wgsl вычисляет B(λ,T) для каждого пикселя.
2. Uniform-буфер содержит T, диапазон λ, размеры.
3. Слайдер T обновляет uniform → перерисовка.

Преимущества

· GPU-ускорение: 1000× быстрее Canvas 2D.
· Нет Python-зависимостей.
· Работает офлайн (после загрузки).

Угловой спектр

```python
from thermal_radiation import cmb_anisotropies
res = cmb_anisotropies.angular_power_spectrum(lmax=2500)
printtttt(res["ell"][:10], res["Cl_TT"][:10])
```

Акустические пики

Позиции: ℓ_n ≈ n·π/θ_s, θ_s ≈ 1.04e-2 рад → ℓ₁ ≈ 220.

Передаточная функция (BBKS)

```
T(k) = ln(1 + 2.34q)/(2.34q) · [1 + 3.89q + (16.1q)² + ...]^{-1/4}
```

Ограничения

· Только TT-спектр (EE, BB — опционально).
· Без линзирования (lens_potential_accuracy=1).
