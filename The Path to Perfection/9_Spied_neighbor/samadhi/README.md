# Samadhi — модель достижения состояния самадхи

Проект моделирует **способность сознания достигать состояния самадхи** —
предельной концентрации, слияния субъекта и объекта, устранения
противоречия «я — мир».

> Это **вычислительная метафора**, а не медицинская или духовная
> инструкция. Модель показывает, как формально описать переход
> сознания к состоянию «собранности воедино».

## Установка
```bash
pip install -e ".[dev,viz]"
Быстрый старт

```bash
python -m samadhi --steps 400 --lr 0.1 --noise 0.005 --export hist.json --plot
```

```python
from samadhi.trainer import train
model, report = train(steps=400, lr=0.1, noise=0.005, seed=42)
print(report.final_level.value, report.reached, report.final_concentration)
```

CLI

```bash
python -m samadhi --steps 600 --lr 0.1 --noise 0.005 --export hist.json --plot
```

Многопользовательская медитация

```python
from samadhi.multipractice import group_meditate
res = group_meditate(n_practitioners=3, steps=300, noise=0.005)
print(res.mean_concentration, res.reached_ratio)
```

Тесты

```bash
pytest -v
