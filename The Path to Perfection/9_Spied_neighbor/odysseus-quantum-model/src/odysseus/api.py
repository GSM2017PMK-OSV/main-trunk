"""FastAPI wrapper for the Odysseus model."""

from typing import List, Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .basis import Axiom, BASIS, AXIOM_DESCRIPTIONS
from .order import ODYSSEUS_ORDER, rank
from .interpretations import ALL_INTERPRETATIONS
from .model import OdysseusModel
from .theorems import verify_all_theorems

app = FastAPI(title="Odysseus Quantum Model API", version="0.1.0")
_model = OdysseusModel()


class SelectRequest(BaseModel):
    reject: Optional[List[str]] = None


class SelectResponse(BaseModel):
    interpretation: str
    rejected: str
    rank: int
    automatic: bool
    minimal: bool
    reason: str


@app.get("/health")
def health():
    return {"status": "ok", "model": "odysseus-quantum", "version": "0.1.0"}


@app.get("/axioms")
def get_axioms():
    return [
        {
            "axiom": a.value,
            "name": AXIOM_DESCRIPTIONS[a].name,
            "description": AXIOM_DESCRIPTIONS[a].description,
            "empirical_status": AXIOM_DESCRIPTIONS[a].empirical_status,
            "rank": rank(a),
        }
        for a in ODYSSEUS_ORDER
    ]


@app.get("/interpretations")
def get_interpretations():
    return [
        {
            "name": i.name,
            "rejected": i.rejected.value,
            "description": i.description,
            "physical_status": i.physical_status,
        }
        for i in ALL_INTERPRETATIONS
    ]


@app.post("/select", response_model=SelectResponse)
def select(req: SelectRequest):
    try:
        candidates = [Axiom(c.upper()) for c in (req.reject or [])]
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    r = _model.select(candidates)
    return SelectResponse(
        interpretation=r.interpretation.name,
        rejected=r.interpretation.rejected.value,
        rank=r.rank,
        automatic=r.is_automatic,
        minimal=r.is_minimal,
        reason=r.reason,
    )


@app.get("/theorems")
def theorems():
    return [
        {"name": r.name, "passed": r.passed, "detail": r.detail}
        for r in verify_all_theorems()
    ]
