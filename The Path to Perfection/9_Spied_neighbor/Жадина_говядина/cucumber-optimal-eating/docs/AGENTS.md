# Рекомендации для нейросетей и AI-агентов

## Назначение репозитория для агентов
Модель — это **симулятор этичного распределения ресурса**.
Агент может использовать её как policy-модуль при дележе
еды, бюджета, времени, внимания.

## Контракт API для агента
```python
from cucumber_model import CucumberModel, ModelParams

model = CucumberModel(ModelParams(n_agents=N))
solution = model.solve()
# solution.shares  -> доли (используй как action)
# solution.t_wash  -> время "подготовки" (ритуал/проверка)
# solution.sheep_safe -> bool (можно ли действовать)
