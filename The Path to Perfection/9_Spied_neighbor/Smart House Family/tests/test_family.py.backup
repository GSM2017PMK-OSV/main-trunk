from src.family.neural_mama import NeuralMama
from src.family.ai_son import AISon
from src.family.lazy_iron_daughter import LazyIron
from src.family.operating_system import FamilyOS


def test_mama_design():
    d = NeuralMama().design_house(2, 100)
    assert d["concrete_total_m3"] > 0


def test_son_mixture():
    m = AISon().calculate_mixture(5, "M300")
    assert m["cement_kg"] == 1750.0


def test_daughter_picks_supplier():
    s = LazyIron().choose_best(10)
    assert "name" in s and "total_cost" in s


def test_os_runs_processes():
    os_obj = FamilyOS()
    os_obj.run_process("test", lambda x: x * 2, 5)
    assert os_obj.status()["processes_run"] == 1
