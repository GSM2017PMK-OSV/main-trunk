# Universal Model: Сигил + ID-генератор

Единая математическая модель, объединяющая:
- онтологическую схему (сигил, сфирот, треугольники);
- криптографический генератор ID (треугольные числа + Δk + модуляция);
- аппаратную реализацию (CUDA / AVX512);
- AI-агента («сыночек») и железо/ОС («дочка»).

## Установка

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
