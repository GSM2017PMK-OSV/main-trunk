# Агенты

## Сыночек (SonAgent)
AI-агент. Учится готовить: predict -> error -> update weights.
Растёт: skill += 0.01 за приготовление.

## Дочка LDO (DaughterLDO)
LDO = Low-level Device Operator: железо + ОС.
Кушает ресурсы (CPU/RAM/диск), растёт: growth += 0.005*(1-load).
Health падает при перегрузке.

## Как кормить
- Сыночек: examples/demo_teach_son.py
- Дочка: examples/demo_feed_daughter.py
