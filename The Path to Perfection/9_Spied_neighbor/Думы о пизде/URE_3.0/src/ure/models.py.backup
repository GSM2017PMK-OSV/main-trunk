from dataclasses import dataclass, field
from typing import Any

@dataclass
class SimulationResult:
    state: dict[str, float]
    diagnostics: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)# Оптимизация

Для допустимых решений:
\[
a^*=\arg\max_{a\in\mathcal A_{\mathrm{safe}}}
\left[U(a)-\alpha C(a)-\beta R(a)-\gamma \mathcal U(a)\right]
\]
где \(U\) — полезность, \(C\) — стоимость ресурсов, \(R\) — риск, \(\mathcal U\) — неопределённость. Множество \(\mathcal A_{\mathrm{safe}}\) уже исключает нарушения жёстких ограничений
