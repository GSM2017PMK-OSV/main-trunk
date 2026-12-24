# OBS Model — единая модель наблюдаемых систем

Математическая база: категория Obs, функтор наблюдения O = P_D ∘ ι,
регуляризованная обратная задача Тихонова, число обусловленности κ_λ,
динамика F(t | D(t)).

## Быстрый старт

```bash
# backend
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload --port 8000

# frontend
cd ../frontend
npm install
npm run dev
