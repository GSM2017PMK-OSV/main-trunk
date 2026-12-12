import os
from pathlib import Path
from fastapi import APIRouter
from api.schemas import HouseRequest
from src.family import NeuralMama, AISon, LazyIron, FamilyOS
from src.construction.house_builder import HouseBuilder

router = APIRouter(prefix="/house", tags=["house"])
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)


@router.post("/build", summary="Построить дом (полный цикл)")
def build_house(req: HouseRequest):
    os_obj = FamilyOS()
    builder = HouseBuilder(NeuralMama(), AISon(), LazyIron(), os_obj, grade=req.grade)
    result = builder.build(req.floors, req.area_m2, req.ambient_temp_c)

    response = {
        "summary": {
            "floors": req.floors,
            "area_m2": req.area_m2,
            "concrete_m3": result["design"]["concrete_total_m3"],
            "os_processes": result["os_status"]["processes_run"],
        },
        "design": result["design"],
        "recipe": result["recipe"],
        "supplier": result["supplier"],
        "full_cycle": result["full_cycle"],
    }

    if req.visualize:
        from src.visualization.plotly_dashboard import build_dashboard
        from src.visualization.plotly_3d_house import build_3d_house
        dash_path = OUTPUT_DIR / f"dashboard_{req.floors}x{req.area_m2}.html"
        house_path = OUTPUT_DIR / f"house3d_{req.floors}x{req.area_m2}.html"
        build_dashboard(result, str(dash_path))
        build_3d_house(result, str(house_path))
        response["visualizations"] = {
            "dashboard": str(dash_path),
            "house_3d": str(house_path),
        }

    return response
