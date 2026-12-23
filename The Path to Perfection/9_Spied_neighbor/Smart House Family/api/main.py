"""FastAPI для Smart House Family"""

from pathlib import Path

from api.routes import concrete, family, house
from api.schemas import HealthResponse
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

app = FastAPI(
    title="Smart House Family API",
    description="Семья нейросетей строит дом: проекты, бетон, полный цикл, визуализация.",
    version="1.0.0",
)


@app.get("/health/live", tags=["health"])
def liveness():
    """Процесс жив — не проверяет зависимости."""
    return {"status": "alive", "ts": datetime.utcnow().isoformat()}


@app.get("/health/ready", tags=["health"])
def readiness():
    """Готов принимать трафик — проверяет критичные зависимости."""
    # Пока у тебя нет БД/Redis — просто заглушка.
    # Когда добавишь — проверяй здесь.
    return {"status": "ready", "ts": datetime.utcnow().isoformat()}


# Старый /health оставь как алиас на /health/ready для совместимости
@app.get("/health", include_in_schema=False)
def health_legacy():
    return readiness()


app.include_router(family.router)
app.include_router(concrete.router)
app.include_router(house.router)

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)
app.mount("/outputs", StaticFiles(directory=str(OUTPUT_DIR)), name="outputs")


@app.get("/health", response_model=HealthResponse, tags=["meta"])
def health():
    return {
        "status": "ok",
        "version": "1.0.0",
        "family": ["NeuralMama", "AISon", "LazyIron", "FamilyOS"],
    }


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/docs")


@app.get("/dashboard", include_in_schema=False)
def latest_dashboard():
    files = sorted(OUTPUT_DIR.glob("dashboard_*.html"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not files:
        return HTMLResponse("<h3>Нет дашбордов. Вызови /house/build с visualize=true.</h3>")
    return HTMLResponse(files[0].read_text(encoding="utf-8"))
