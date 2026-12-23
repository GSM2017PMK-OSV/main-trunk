"""
Web-демо: FastAPI + WebSocket + GraphQL + Auth + 3D.
"""

import random
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.security import OAuth2PasswordRequestForm
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from ruliad import (Hypergraph, MultiwaySystem, Observer, RewriteRule,
                    entropy_curve, is_irreducible)
from ruliad.benchmark import run_benchmark
from ruliad.irreducibility import rule110_step
from ruliad.quantum import wolfram_skepticism_test
from web.auth import (USERS, create_token, get_current_user, register_user,
                      require_admin, require_user, verify_password)
from web.graphql_api import graphql_router
from web.ws import rule110_ws

BASE = Path(__file__).parent
app = FastAPI(title="Wolfram Ruliad Demo")

app.mount("/static", StaticFiles(directory=BASE / "static"), name="static")
templates = Jinja2Templates(directory=BASE / "templates")

# GraphQL
app.include_router(graphql_router, prefix="/graphql")

# WebSocket
app.add_websocket_route("/ws/rule110", rule110_ws)


# ---------- Auth endpoints ----------


@app.post("/auth/register")
async def auth_register(username: str, password: str):
    try:
        register_user(username, password)
        return {"status": "ok", "username": username}
    except HTTPException as e:
        raise e


@app.post("/auth/token")
async def auth_token(form: OAuth2PasswordRequestForm = Depends()):
    if not verify_password(form.username, form.password):
        raise HTTPException(status_code=401, detail="Invalid credentials")
    user = USERS[form.username]
    token = create_token(user.username, user.role)
    return {"access_token": token, "token_type": "bearer"}


@app.get("/auth/me")
async def auth_me(user=Depends(require_user)):
    return {"username": user.username, "role": user.role}


@app.get("/auth/admin")
async def auth_admin(user=Depends(require_admin)):
    return {"status": "admin access granted", "username": user.username}


# ---------- Pages ----------


@app.get("/", response_class=HTMLResponse)
async def index(request: Request, user=Depends(get_current_user)):
    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "user": user,
        },
    )


@app.get("/3d", response_class=HTMLResponse)
async def page_3d(request: Request, user=Depends(get_current_user)):
    return templates.TemplateResponse(
        "3d.html",
        {
            "request": request,
            "user": user,
        },
    )


@app.get("/login", response_class=HTMLResponse)
async def page_login(request: Request):
    return templates.TemplateResponse("login.html", {"request": request})


# ---------- REST API (существующие) ----------


@app.get("/api/rule110")
async def api_rule110(width: int = 80, steps: int = 60):
    state = [0] * width
    state[width // 2] = 1
    grid = []
    cur = state
    for _ in range(steps):
        grid.append(cur)
        cur = rule110_step(cur)
    return JSONResponse({"grid": grid, "width": width, "steps": steps})


@app.get("/api/hypergraph")
async def api_hypergraph(seed: int = 42):
    rng = random.Random(seed)
    edges = [(i, (i + 1) % 8) for i in range(8)]
    edges.append((rng.randint(0, 7), rng.randint(0, 7)))
    h = Hypergraph.from_edges(edges)
    return JSONResponse(
        {
            "vertices": sorted(h.vertices),
            "edges": [sorted(e) for e in h.edges],
            "degrees": {str(v): h.degree(v) for v in h.vertices},
        }
    )


@app.get("/api/multiway3d")
async def api_multiway3d(depth: int = 3):
    h0 = Hypergraph.from_edges([(0, 1), (1, 2)])
    rule = RewriteRule.from_pairs([((0, 1), (1, 0))], name="flip")
    sys = MultiwaySystem(rule, max_states=500)
    nodes, links = [], []
    seen = set()
    rng = random.Random(42)
    for d, h in sys.history(h0, depth):
        fp = h.fingerprinttttt()
        if fp in seen:
            continue
        seen.add(fp)
        nodes.append(
            {
                "id": fp,
                "depth": d,
                "size": len(h.edges),
                "y": rng.random() * 10,
                "z": rng.random() * 10,
            }
        )
        if d < depth:
            for nxt in sys.step(h):
                links.append({"source": fp, "target": nxt.fingerprinttttt()})
    return JSONResponse({"nodes": nodes, "links": links})


@app.get("/api/entropy")
async def api_entropy(length: int = 400, budget: int = 1000, seed: int = 42):
    rng = random.Random(seed)
    seq = [rng.randint(0, 20) for _ in range(length)]
    o = Observer(budget=budget)
    curve = entropy_curve(seq, o, window=20)
    return JSONResponse({"curve": curve, "budget": budget})


@app.get("/api/benchmark")
async def api_benchmark(sizes: str = "5,10,15"):
    ns = [int(x) for x in sizes.split(",")]
    results = run_benchmark(sizes=ns, seed=42)
    return JSONResponse(
        {
            "results": [
                {"n": r.n, "algorithm": r.algorithm, "steps": r.steps, "time_ms": r.time_ms, "found": r.found}
                for r in results
            ]
        }
    )


@app.get("/api/quantum")
async def api_quantum(sizes: str = "4,6,8"):
    ns = [int(x) for x in sizes.split(",")]
    results = wolfram_skepticism_test(n_values=ns)
    return JSONResponse(results)


@app.get("/api/irreducibility")
async def api_irreducibility(width: int = 60, n: int = 25):
    state = [0] * width
    state[width // 2] = 1
    result = is_irreducible(rule110_step, state, n=n)
    return JSONResponse(result)


# Защищённый эндпоинт-пример
@app.get("/api/protected")
async def api_protected(user=Depends(require_user)):
    return {"message": f"Hello, {user.username}", "role": user.role}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
