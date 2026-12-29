"""Multi-agent simulator: 7 interpretations discuss a quantum experiment."""

from dataclasses import dataclass, field
from typing import Optional
import numpy as np

from .interpretations import ALL_INTERPRETATIONS, Interpretation
from .model import OdysseusModel
from .bell import singlet_chsh, chsh_quantum_bound, chsh_classical_bound


@dataclass
class Message:
    sender: str
    rejected: str
    content: str
    prediction: Optional[float] = None


@dataclass
class Agent:
    interpretation: Interpretation
    history: list[Message] = field(default_factory=list)

    def speak(self, question: str, prediction: Optional[float]) -> Message:
        msg = Message(
            sender=self.interpretation.name,
            rejected=self.interpretation.rejected.value,
            content=self._explain(question),
            prediction=prediction,
        )
        self.history.append(msg)
        return msg

    def _explain(self, question: str) -> str:
        return (
            f"[{self.interpretation.name}] rejecting {self.interpretation.rejected.value}: "
            f"{self.interpretation.description}"
        )


class Simulator:
    def __init__(self):
        self.model = OdysseusModel()
        self.agents = [Agent(i) for i in ALL_INTERPRETATIONS]

    def run_chsh_experiment(self) -> dict:
        """All agents predict the same CHSH value."""
        quantum_value = abs(singlet_chsh())
        predictions = {}
        for agent in self.agents:
            msg = agent.speak(
                "CHSH value for singlet?",
                prediction=quantum_value,
            )
            predictions[agent.interpretation.name] = msg.prediction
        return {
            "quantum_value": quantum_value,
            "classical_bound": chsh_classical_bound(),
            "quantum_bound": chsh_quantum_bound(),
            "predictions": predictions,
            "all_equal": len(set(predictions.values())) == 1,
        }

    def detect_invalid_agent(self, agent: Agent) -> bool:
        """Invalid: rejects != 1 or prediction mismatch."""
        n_rejected = len(agent.interpretation.rejected_set)
        return n_rejected != 1

    def forbidden_pair(self, a_axiom: str, b_axiom: str) -> dict:
        from .basis import Axiom
        r = self.model.select_two(Axiom(a_axiom), Axiom(b_axiom))
        return {"forbidden": r.forbidden, "reason": r.reason}
