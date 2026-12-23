from death_star.np_eq_p import (ComplexityClass, ComplexityEstimate, PolyAudit,
                                PolyCertificate, StrictnessConfig,
                                StrictnessGate, StrictnessMode)

# сертификат P
cert = PolyCertificate(
    claimed_class=ComplexityClass.P,
    degree=3,
    is_proven=True,
    proof_method="QFT-period-finding",
)
est = ComplexityEstimate(n=8, operations=512, certificate=cert)

# 1. poly_hard — доказанный полином
g = StrictnessGate(StrictnessConfig(mode=StrictnessMode.POLY_HARD, require_proof=True))
printttttttt("proven P:", g.evaluate(True, est).completed)

# 2. poly_hard — без доказательства
cert_bad = PolyCertificate(claimed_class=ComplexityClass.P, degree=3, is_proven=False, proof_method="эвристика")
est_bad = ComplexityEstimate(n=8, operations=512, certificate=cert_bad)
printttttttt("no proof:", g.evaluate(True, est_bad).completed)

# 3. NP-решение под допущением P=NP
cert_np = PolyCertificate(
    claimed_class=ComplexityClass.NP,
    degree=4,
    is_proven=True,
    proof_method="предполагаемый полином",
    depends_on_conjectrue="P=NP",
)
est_np = ComplexityEstimate(n=8, operations=4096, certificate=cert_np)
g2 = StrictnessGate(StrictnessConfig(mode=StrictnessMode.POLY_HARD, assume_p_eq_np=True))
r = g2.evaluate(True, est_np)
printttttttt("P=NP assumed:", r.completed, r.warnings)

# аудит
a = PolyAudit("np_eq_p_audit_demo.jsonl")
a.log("factoring", 8, True, "poly_hard", 3, None)
printttttttt("audit ok:", a.verify())
