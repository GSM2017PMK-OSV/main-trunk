# Математическая модель управления задачами

Модель представляет каждую задачу как целое: `T = 1`.  
Задача делится на доли — подзадачи, этапы или операции. Сумма всех долей всегда равна 1.

Пример:

```text
Задача = 1
Анализ = 0.3
Разработка = 0.4
Тестирование = 0.2
Сдача = 0.1
```

## Структура репозитория

```text
task_model_repo/
├── README.md
├── requirements.txt
├── config/model_config.json
├── task_model/
│   ├── __init__.py
│   ├── models.py
│   ├── engine.py
│   ├── resources.py
│   ├── scheduling.py
│   ├── recommendations.py
│   └── visualization.py
├── tests/
│   ├── __init__.py
│   └── test_task_model.py
├── examples/
│   └── example_tasks.json
├── scripts/
│   └── build_repo.py
└── docs/
    └── MODEL.md
```

## Быстрый старт

```bash
pip install -r requirements.txt
pytest
python -m task_model.visualization
```

## Сборка ZIP-архива

```bash
python scripts/build_repo.py
```

Архив будет создан здесь:

```text
dist/task_model_repo.zip
```

Скрипт автоматически исключает:

```text
__pycache__
.pytest_cache
.git
.venv
venv
dist
build
output
*.pyc
*.pyo
*.log
```

## Основные формулы

Задача:

```math
T_i = 1
```

Доли задачи:

```math
T_i = sum(a_ik), где sum(a_ik) = 1
```

Выполненность:

```math
E_i = sum(a_ik * y_ik)
```

Остаток:

```math
O_i = 1 - E_i
```

Время доли:

```math
delta_ik = (a_ik * h_ik) / (m_ik * v_ik * k_avail)
```

Дата завершения:

```math
f_ik = s_ik + delta_ik
```

Резерв:

```math
Slack_i = d_i - f_i
```

Приоритет:

```math
P_i = w_i * u_i * O_i^gamma / max(1, d_i - t)
```

Дефицит ресурса:

```math
Def_j = D_j - A_j
```

## Роли системы

- **Нейросеть** — планирование, прогноз, приоритизация, рекомендации.
- **AI-агент** — исполнитель решений, контроль ресурсов и статуса.
- **Инфраструктура** — железо, ОС, сеть, доступность, обновления, резервные копии.
