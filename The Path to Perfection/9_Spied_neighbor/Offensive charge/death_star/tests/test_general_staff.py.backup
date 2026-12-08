from death_star.config import ModelConfig
from death_star.general_staff.assessment import ThreatAssessment
from death_star.general_staff.coordination import Coordinator
from death_star.general_staff.gs_core import GeneralStaff
from death_star.general_staff.gs_loop import GSloop
from death_star.general_staff.metastrategy import Metastrategy
from death_star.general_staff.planning import PlanningCell


def test_gs_assess():
    gs = GeneralStaff(ModelConfig(n=4))
    a = gs.assess({"p_theta": 0.9})
    assert a["threat"] == "war"


def test_gs_decide():
    gs = GeneralStaff(ModelConfig(n=4))
    d = gs.decide({"p_theta": 0.9})
    assert "strategy" in d
    assert "eps" in d


def test_metastrategy():
    m = Metastrategy(ModelConfig())
    assert m.select_doctrine("war", {"budget": 1e6}) == "siege"
    assert m.select_doctrine("calm", {}) == "blitz"


def test_planning():
    p = PlanningCell(ModelConfig())
    assert p.suggest_T("war") > p.suggest_T("calm")
    assert len(p.g_structure()) == 9


def test_coordinator():
    c = Coordinator(ModelConfig())
    r = c.coordinate("war", {"budget": 1e6})
    assert r["doctrine"] == "siege"
    assert r["eps"] == 1


def test_assessment():
    a = ThreatAssessment(ModelConfig(n=4))
    r = a.evaluate({"p_theta": 0.9, "q": 1e-3})
    assert r["threat_level"] == "war"


def test_gs_loop():
    loop = GSloop(ModelConfig(n=4))
    hist = loop.run(steps=2)
    assert len(hist) == 2
    assert "decision" in hist[0]
