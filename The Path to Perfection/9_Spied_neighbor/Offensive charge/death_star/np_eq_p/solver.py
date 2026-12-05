"""Решатель: результат засчитывается только при P-сертификате."""
from dataclasses import dataclass, field
from .gate import StrictnessGate, StrictnessConfig, GateResult
from .certificate import (
    PolyCertificate, ComplexityEstimate, ComplexityClass,
)

@dataclass
class SolveResult:
    answer: object
    valid: bool
    gate: GateResult
    certificate: PolyCertificate
    operations: int

class PolySolver:
    """Обёртка над любым решателем с P-строгостью."""

    def __init__(self, cfg: StrictnessConfig):
        self.cfg = cfg
        self.gate = StrictnessGate(cfg)

    def solve(self, algorithm, n: int, *args, **kwargs) -> SolveResult:
        """algorithm(n, *args) -> (answer, valid, cert)"""
        answer, valid, cert = algorithm(n, *args, **kwargs)
        est = ComplexityEstimate(
            n=n, operations=cert.degree ** max(1, n), certificate=cert)
        g = self.gate.evaluate(valid, est)
        return SolveResult(answer=answer, valid=valid, gate=g,
                           certificate=cert, operations=est.operations)

    def require(self, algorithm, n: int, *args, **kwargs) -> SolveResult:
        r = self.solve(algorithm, n, *args, **kwargs)
        if not r.gate.completed:
            raise RuntimeError(f"Задача не выполнена за P: {r.gate.reason}")
        return r
