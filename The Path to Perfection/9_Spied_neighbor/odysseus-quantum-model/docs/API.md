# API

```bash
uvicorn odysseus.api:app --reload
Endpoints:

· GET /health
· GET /axioms
· GET /interpretations
· POST /select — body: {"reject": ["R","U"]}
· GET /theorems

Пример:

```bash
curl -X POST localhost:8000/select \
  -H "Content-Type: application/json" \
  -d '{"reject": ["U"]}'
```

```

---

## 🚀 Финальный запуск

```bash
# 1. Установка
pip install -e .
pip install fastapi uvicorn jupyter

# 2. CLI
odysseus list
odysseus select --reject U
odysseus two R U
odysseus theorems

# 3. API
uvicorn odysseus.api:app --reload
# → http://localhost:8000/docs

# 4. Агенты
python scripts/run_agents.py

# 5. Бенчмарк
python scripts/benchmark.py

# 6. Ноутбук
jupyter notebook notebooks/odysseus_demo.ipynb

# 7. Тесты
pytest tests/ -v

# 8. CI (локально)
act  # или push в GitHub
