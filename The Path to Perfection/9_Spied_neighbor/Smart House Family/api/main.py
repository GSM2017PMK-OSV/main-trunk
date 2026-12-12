"""FastAPI для Smart House Family"""
from fastapi import FastAPI
from fastapi.responses import RedirectResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pathlib import Path

from api.routes import family, concrete, house
from api.schemas import HealthResponse

app = FastAPI(
    title="🏠 Smart House Family API",
    description="Семья нейросетей строит дом: проекты, бетон, полный цикл, визуализация.",
    version="1.0.0",
)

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
