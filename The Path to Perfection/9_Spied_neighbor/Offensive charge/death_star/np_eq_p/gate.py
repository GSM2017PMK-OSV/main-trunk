"""Ворота P-строгости: пропускают только полиномиальные решения."""
from dataclasses import dataclass, field
from enum import Enum
from .certificate import ComplexityEstimate, ComplexityClass

class StrictnessMode(str, Enum):
    EMPIRICAL = "empirical"
    POLY_CONDITIONAL = "poly_conditional"
    POLY_HARD = "poly_hard"

@dataclass
class StrictnessConfig:
    mode: StrictnessMode = StrictnessMode.EMPIRICAL
    max_degree: int = 6
    assume_p_eq_np: bool = False
    require_proof: bool = True

@dataclass
class GateResult:
    completed: bool
    reason: str
    estimate: ComplexityEstimate | None = None
    warnings: list = field(default_factory=list)

class StrictnessGate:
    def __init__(self, cfg: StrictnessConfig):
        self.cfg = cfg

    def evaluate(self, valid: bool,
                 estimate: ComplexityEstimate | None) -> GateResult:
        if self.cfg.mode == StrictnessMode.EMPIRICAL:
            return GateResult(valid, "empirical", estimate)

        if estimate is None:
            return GateResult(False, "нет сертификата", None,
                              ["poly-режим требует оценку"])

        errs = estimate.certificate.validate()
        if errs:
            return GateResult(False, "; ".join(errs), estimate, errs)

        poly = estimate.is_polynomial(self.cfg.max_degree)
        if not poly:
            return GateResult(False,
                              f"deg={estimate.empirical_degree()} > {self.cfg.max_degree}",
                              estimate)

        cert = estimate.certificate
        warnings = []

        if self.cfg.mode == StrictnessMode.POLY_HARD:
            if self.cfg.require_proof and not cert.is_proven:
                return GateResult(False, "полином не доказан", estimate)
            if cert.depends_on_conjecture:
                if not self.cfg.assume_p_eq_np:
                    return GateResult(
                        False,
                        f"зависит от {cert.depends_on_conjecture}",
                        estimate,
                        ["включите assume_p_eq_np=True"],
                    )
                warnings.append(
                    f"принято допущение {cert.depends_on_conjecture} (не доказано)")
            return GateResult(valid and poly, "poly_hard", estimate, warnings)

        # POLY_CONDITIONAL
        return GateResult(valid and poly, "poly_conditional", estimate, warnings)
