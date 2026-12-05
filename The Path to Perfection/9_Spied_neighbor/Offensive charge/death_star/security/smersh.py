"""СМЕРШ: военная контрразведка ГШ.

Функции:
- выявление шпионов и диверсантов
- проверка персонала (агентов, LLM)
- фильтрация внутренних угроз
- «смерш» = смерть шпионам
"""
from dataclasses import dataclass, field
import hashlib

@dataclass
class Agent:
    id: str
    role: str
    trust: float = 1.0
    flagged: bool = False
    history: list = field(default_factory=list)

class Smersh:
    """Военная контрразведка: проверка агентов и внутренних процессов."""

    def __init__(self, threshold: float = 0.6):
        self.threshold = threshold
        self.agents: dict[str, Agent] = {}
        self.blacklist: set[str] = set()
        self.audit_log: list[dict] = []

    def register_agent(self, agent_id: str, role: str) -> Agent:
        a = Agent(id=agent_id, role=role)
        self.agents[agent_id] = a
        return a

    def vet(self, agent_id: str, evidence: dict) -> dict:
        """Проверка агента: доверие по уликам."""
        a = self.agents.get(agent_id)
        if not a:
            return {"error": "unknown agent"}
        score = 1.0
        for k, v in evidence.items():
            if k in ("anomaly", "exfiltration", "unauthorized"):
                score -= v * 0.5
            elif k in ("good", "reliable"):
                score += v * 0.1
        a.trust = max(0.0, min(1.0, score))
        a.history.append(evidence)
        if a.trust < self.threshold:
            a.flagged = True
            self.blacklist.add(agent_id)
        self.audit_log.append({"agent": agent_id, "trust": a.trust,
                                "flagged": a.flagged})
        return {"agent": agent_id, "trust": a.trust, "flagged": a.flagged}

    def detect(self, threat) -> dict:
        """Обнаружение внутренней угрозы."""
        flagged = [aid for aid, a in self.agents.items() if a.flagged]
        return {"blocked": len(flagged) > 0, "flagged": flagged}

    def purge(self, agent_id: str) -> bool:
        """Изоляция скомпрометированного агента."""
        if agent_id in self.agents:
            self.agents[agent_id].flagged = True
            self.blacklist.add(agent_id)
            return True
        return False
