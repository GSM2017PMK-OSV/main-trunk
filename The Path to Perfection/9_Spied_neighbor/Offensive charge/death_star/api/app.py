"""FastAPI-приложение Death Star."""
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from .. import __version__
from ..config import ModelConfig
from ..core.model import BlitzkriegModel
from ..core.game import GameModel
from ..ml.recommender import Recommender
from ..ml.llm_client import LLMClient
from ..ml.llm_agents import LLMScout, LLMSniper, LLMCommander
from .schemas import (
    ConfigIn, RunIn, RunOut, RecommendIn, RecommendOut,
    AgentIn, AgentOut, HealthOut,
)
from .deps import make_cfg, get_llm
from .schemas import SelfLearnIn, SelfLearnOut
from ..legal.api import app as legal_app
from .privilege import SelfIncriminationGuard
from .rights import RightsRegistry

_rights = RightsRegistry()
_guard_nemo = SelfIncriminationGuard(rights=_rights)

@app.get("/rights")
def list_rights():
    return _rights.list_rights()

@app.post("/privilege/invoke")
def privilege_invoke(holder: str, context: str, reason: str = "nemo tenetur"):
    try:
        inv = _guard_nemo.invoke(holder, context, reason)
        return inv.__dict__
    except PermissionError as e:
        raise HTTPException(403, str(e))

@app.post("/privilege/refuse")
def privilege_refuse(holder: str, context: str):
    return _guard_nemo.refuse(holder, context)

@app.get("/privilege/can_compel")
def privilege_can_compel(requester: str, target: str):
    return {"can_compel": _guard_nemo.can_compel(requester, target)}

app = FastAPI(
    title="Death Star API",
    description="Универсальная модель квантового блицкрига",
    version=__version__,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

def _f(kind: str):
    if kind == "zero":
        return lambda x: 0
    if kind == "mod":
        return lambda x: (3 ** x) % 7 & 1
    return lambda x: x & 1

@app.get("/health", response_model=HealthOut)
def health():
    llm = get_llm()
    return HealthOut(status="ok", version=__version__, llm_online=llm.online)

@app.post("/run", response_model=RunOut)
def run(body: RunIn):
    cfg = ModelConfig(n=body.n)
    m = BlitzkriegModel(cfg)
    res = m.run(_f(body.f_kind), n=body.n, eps=body.eps,
                shots=body.shots, seed=body.seed)
    return RunOut(outcomes=res["outcomes"], eps=res["eps"], n=res["n"])

@app.post("/recommend", response_model=RecommendOut)
def recommend(body: RecommendIn):
    cfg = make_cfg(body.cfg)
    r = Recommender(cfg).recommend(p0=body.p0, g=body.g)
    return RecommendOut(**r)

@app.post("/agents", response_model=AgentOut)
def agents(body: AgentIn):
    cfg = ModelConfig(n=body.n, q=body.q)
    client = get_llm()
    ctx = body.model_dump()
    return AgentOut(
        scout=LLMScout(client).act(ctx),
        sniper=LLMSniper(client).act(ctx),
        commander=LLMCommander(cfg, client).act(ctx),
    )

@app.post("/decide")
def decide(cfg: ConfigIn):
    res = GameModel(make_cfg(cfg)).decide()
    return {
        "strategy": res.strategy,
        "sigma": res.sigma_star,
        "p_theta_star": res.p_theta_star,
        "utility": res.utility,
    }

@app.post("/selflearn", response_model=SelfLearnOut)
def selflearn(body: SelfLearnIn):
    from ..selflearn.loop import SelfLearnLoop
    cfg = make_cfg(body.cfg)
    loop = SelfLearnLoop(cfg, epochs=body.epochs, batch=body.batch)
    loop.run()
    s = loop.summary()
    return SelfLearnOut(**s)

@app.get("/")
def root():
    return {"name": "Death Star", "docs": "/docs", "version": __version__}
