from api.schemas import ConcreteRequest
from fastapi import APIRouter, HTTPException

from src.construction.concrete_factory import ConcreteFactory
from src.construction.concrete_pouring import ConcretePouring
from src.construction.recipe_book import RECIPES

router = APIRouter(prefix="/concrete", tags=["concrete"])


@router.get("/recipes", summary="Все рецепты марок")
def recipes():
    return RECIPES


@router.post("/calculate", summary="Расчёт ингредиентов")
def calculate(req: ConcreteRequest):
    try:
        factory = ConcreteFactory(req.grade)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {
        "recipe": factory.calculate(req.volume_m3),
        "instructions": factory.step_by_step_instructions(),
        "safety": factory.safety_rules(),
        "quality": factory.quality_checks(),
    }


@router.post("/full-cycle", summary="Полный цикл работ (7 этапов)")
def full_cycle(req: ConcreteRequest):
    pour = ConcretePouring(
        volume_m3=req.volume_m3,
        ambient_temp_c=req.ambient_temp_c,
        grade=req.grade,
        mixer_method=req.mixer_method,
        compaction_method=req.compaction_method,
    )
    return pour.full_plan()
