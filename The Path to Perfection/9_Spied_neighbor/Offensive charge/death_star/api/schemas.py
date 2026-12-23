"""Pydantic-схемы API"""
from pydantic import BaseModel, Field


class ConfigIn(BaseModel):
    n:  = Field(8, ge=1, le=30)
    q: float = Field(1e-3, gt=0, le=1)
    gamma: float = 1.0
    c_min: float = 1e-3
    budget: float = 1e6
    tau_max: float = 1e6
    V: float = 100.0
    L: float = 50.0
    p_theta: float = Field(0.5, ge=0, le=1)
    eta: float = Field(0.999, gt=0, lt=1)

class RunIn(BaseModel):
    n:  = Field(4, ge=1, le=15)
    eps:  = Field(0, ge=0, le=1)
    shots:  = Field(5, ge=1, le=1000)
    seed:  | None = None
    f_kind: str = Field("parity", pattern="^(parity|zero|mod)$")

class RunOut(BaseModel):
    outcomes: list[]
    eps: 
    n: 

class RecommendIn(BaseModel):
    cfg: ConfigIn = ConfigIn()
    p0: float = Field(0.4, gt=0, le=1)
    g:  = Field(10, ge=0, le=10_000)

class RecommendOut(BaseModel):
    strategy: str
    sigma: float
    p_theta_star: float
    p: float
    T: 
    g_max: float
    utility: float
    warnings: list[str]

class AgentIn(BaseModel):
    n:  = 8
    q: float = 1e-3
    strong: bool = False
    g:  = 10
    p0: float = 0.4

class AgentOut(BaseModel):
    scout: str
    
    sniper: str
    commander: str

class HealthOut(BaseModel):
    status: str
    version: str
    llm_online: bool

 class SelfLearnIn(BaseModel):
    cfg: ConfigIn = ConfigIn()
    epochs:  = Field(10, ge=1, le=1000)
    batch:  = Field(8, ge=1, le=256)

 class SelfLearnOut(BaseModel):
    epochs: 
    final_acc: float
    max_acc: float
    final_loss: float
    memory: dict
    best_cfg: dict
