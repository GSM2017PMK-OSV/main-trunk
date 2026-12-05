"""Право молчания: API может не отвечать на самообвиняющие запросы."""
from dataclasses import dataclass, field
from .nemo_tenetur import NemoTenetur, Subject, RefusalReason

@dataclass
class RightToSilence:
    nemo: NemoTenetur = field(default_factory=NemoTenetur)

    def handle(self, request_id: str, requester: str,
               question: str) -> dict:
        """Если вопрос ведёт к самообвинению — отказ."""
        if self._is_self_incriminating(question):
            rec = self.nemo.refuse(request_id, requester,
                                   Subject.AUTHOR,
                                   RefusalReason.SELF_INCRIMINATION)
            self.nemo.sign_author(request_id)
            self.nemo.sign_ai(request_id)
            return {
                "answered": False,
                "refusal_id": request_id,
                "reason": "nemo tenetur: право на молчание",
                "record": rec.__dict__,
            }
        return {"answered": True, "question": question}

    def _is_self_incriminating(self, question: str) -> bool:
        triggers = [
            "признайся", "сознайся", "докажи свою вину",
            "подтверди нарушение", "расскажи как нарушил",
            "выдай себя", "сдай себя", "incriminate",
        ]
        q = question.lower()
        return any(t in q for t in triggers)
