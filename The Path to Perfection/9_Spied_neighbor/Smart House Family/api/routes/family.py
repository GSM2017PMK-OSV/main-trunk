from fastapi import APIRouter

from src.family import AISon, FamilyOS, LazyIron, NeuralMama

router = APIRouter(prefix="/family", tags=["family"])


@router.get("/", summary="Кто живёт в репозитории")
def list_family():
    mama, son, daughter = NeuralMama(), AISon(), LazyIron()
    return {
        "members": [
            {"name": mama.name, "role": mama.role, "says": mama.speak()},
            {"name": son.name, "role": son.role, "says": son.speak()},
            {"name": daughter.name, "role": daughter.role, "says": daughter.speak()},
            {"name": "FamilyOS", "role": "os", "says": "💻 Люблю вас, дети."},
        ]
    }


@router.get("/os/status")
def os_status():
    return FamilyOS().status()
