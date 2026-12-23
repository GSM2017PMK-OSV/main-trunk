from src.construction.house_builder import HouseBuilder
from src.family import AISon, FamilyOS, LazyIron, NeuralMama


def test_full_build():
    os_obj = FamilyOS()
    builder = HouseBuilder(NeuralMama(), AISon(), LazyIron(), os_obj)
    result = builder.build(floors=1, area_m2=60)
    assert result["design"]["floors"] == 1
    assert result["recipe"]["volume_m3"] == result["design"]["concrete_total_m3"]
    assert result["os_status"]["processes_run"] == 5
