"""Сертификат полиномиальности: чем и как доказано."""
from dataclasses import dataclass, field
from enum import Enum
import math

class ComplexityClass(str, Enum):
    P = "P"
    NP = "NP"
    EXP = "EXP"
    UNKNOWN = "UNKNOWN"

@dataclass
class PolyCertificate:
    """Сертификат: класс, степень, доказательство, допущение."""
    claimed_class: ComplexityClass
    degree: int
    is_proven: bool
    proof_method: str
    depends_on_conjecture: str | None = None
    notes: str = ""

    def validate(self) -> list[str]:
        errs = []
        if self.degree < 0:
            errs.append("degree < 0")
        if self.claimed_class == ComplexityClass.P and not self.is_proven:
            errs.append("P без доказательства")
        if self.depends_on_conjecture and not self.is_proven:
            errs.append("допущение без доказательства")
        return errs

@dataclass
class ComplexityEstimate:
    n: int
    operations: int
    certificate: PolyCertificate

    def empirical_degree(self) -> int:
        if self.n <= 1:
            return 0
        return int(round(math.log(self.operations + 1) / math.log(self.n)))

    def is_polynomial(self, max_degree: int = 6) -> bool:
        return self.empirical_degree() <= max_degree

    def label(self) -> str:
        return f"{self.certificate.claimed_class.value}(deg≈{self.empirical_degree()})"
