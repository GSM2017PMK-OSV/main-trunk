import pytest
from death_star.np_eq_p import (ComplexityClass, ComplexityEstimate, PolyAudit,
                                PolyCertificate, PolySolver, Reduction,
                                ReductionRegistry, StrictnessConfig,
                                StrictnessGate, StrictnessMode)


def _cert(cls=ComplexityClass.P, deg=3, proven=True, dep=None):
    return PolyCertificate(
        claimed_class=cls,
        degree=deg,
        is_proven=proven,
        proof_method="test",
        depends_on_conjecture=dep,
    )


def _est(n=8, ops=512, cert=None):
    return ComplexityEstimate(n=n, operations=ops, certificate=cert or _cert())


def test_empirical():
    g = StrictnessGate(StrictnessConfig(mode=StrictnessMode.EMPIRICAL))
    assert g.evaluate(True, _est()).completed


def test_poly_hard_no_proof_rejects():
    g = StrictnessGate(StrictnessConfig(mode=StrictnessMode.POLY_HARD, require_proof=True))
    r = g.evaluate(True, _est(cert=_cert(proven=False)))
    assert not r.completed


def test_poly_hard_proof_accepts():
    g = StrictnessGate(StrictnessConfig(mode=StrictnessMode.POLY_HARD, require_proof=True))
    assert g.evaluate(True, _est(cert=_cert(proven=True))).completed


def test_degree_too_high():
    g = StrictnessGate(StrictnessConfig(mode=StrictnessMode.POLY_HARD, max_degree=2))
    assert not g.evaluate(True, _est(n=8, ops=8**5, cert=_cert(deg=5))).completed


def test_conjecture_requires_assumption():
    g = StrictnessGate(StrictnessConfig(mode=StrictnessMode.POLY_HARD, assume_p_eq_np=False))
    assert not g.evaluate(True, _est(cert=_cert(dep="P=NP"))).completed


def test_conjecture_with_assumption():
    g = StrictnessGate(StrictnessConfig(mode=StrictnessMode.POLY_HARD, assume_p_eq_np=True))
    r = g.evaluate(True, _est(cert=_cert(dep="P=NP")))
    assert r.completed and r.warnings


def test_solver_requires_p():
    solver = PolySolver(StrictnessConfig(mode=StrictnessMode.POLY_HARD, require_proof=True))

    def alg(n):
        return (42, True, _cert(proven=True))

    r = solver.require(alg, 8)
    assert r.answer == 42


def test_solver_rejects_non_p():
    solver = PolySolver(StrictnessConfig(mode=StrictnessMode.POLY_HARD, require_proof=True))

    def alg(n):
        return (42, True, _cert(proven=False))

    with pytest.raises(RuntimeError):
        solver.require(alg, 8)


def test_reduction_chain():
    reg = ReductionRegistry()
    reg.add(Reduction("A", "B", True))
    reg.add(Reduction("B", "C", True))
    assert reg.is_poly_chain("A", "C", assume_p_eq_np=True)


def test_reduction_conjecture():
    reg = ReductionRegistry()
    reg.add(Reduction("A", "B", True, depends_on="P=NP"))
    assert not reg.is_poly_chain("A", "B", assume_p_eq_np=False)
    assert reg.is_poly_chain("A", "B", assume_p_eq_np=True)


def test_audit(tmp_path):
    a = PolyAudit(str(tmp_path / "a.jsonl"))
    a.log("task", 8, True, "ok", 3, None)
    assert a.verify()
