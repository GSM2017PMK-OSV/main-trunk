markdown
# Julia-бэкенд

## Зачем
Julia компилируется в нативный код и часто быстрее NumPy на больших массивах.

## Установка
```bash
pip install juliacall
```

Использование

```python
from thermal_radiation import julia_bridge
B = julia_bridge.B_nu_julia(nu, 5778.0)
```

Тесты Julia

```bash
cd julia
julia --project=. -e 'using Pkg; Pkg.test()'
```

Сравнение скорости

```python
from thermal_radiation import julia_bridge
julia_bridge.benchmark()

Результат

jupyterlite/_output/index.html — открыть в браузере.

Добавление пакета

build.py собирает wheel thermal_radiation и кладёт в _output/files/.
В ноутбуке:

```python
import micropip
await micropip.install("thermal-radiation")
```

Публикация

GitHub Pages: положить _output/ в ветку gh-pages.
