from __future__ import annotations
from pathlib import Path
from typing import Any
import yaml
from .config import ModelConfig, AgentSpec


def config_to_dict(cfg: ModelConfig) -> dict[str, Any]:
    return {
        "zones": cfg.zones,
        "zone_positions": cfg.zone_positions,
        "sigma": cfg.sigma,
        "dt": cfg.dt,
        "t_end": cfg.t_end,
        "seed": cfg.seed,
        "agents": {
            name: {
                "r": s.r, "K": s.K, "gamma": s.gamma, "delta": s.delta,
                "lam": s.lam, "mu": s.mu, "nu": s.nu, "chi": s.chi,
                "eta": s.eta, "w_e": s.w_e, "w_p": s.w_p, "w_c": s.w_c,
                "w_h": s.w_h, "home": s.home, "discount": s.discount,
            }
            for name, s in cfg.agents.items()
        },
        "alpha": [{"prey": k[0], "predator": k[1], "value": v} for k, v in cfg.alpha.items()],
        "beta": [{"eater": k[0], "source": k[1], "value": v} for k, v in cfg.beta.items()],
    }


def config_from_dict(d: dict[str, Any]) -> ModelConfig:
    cfg = ModelConfig(
        zones=d.get("zones", []),
        zone_positions=d.get("zone_positions", []),
        sigma=d.get("sigma", 1.0),
        dt=d.get("dt", 0.01),
        t_end=d.get("t_end", 50.0),
        seed=d.get("seed", 42),
    )
    cfg.agents = {name: AgentSpec(name=name, **spec) for name, spec in d["agents"].items()}
    cfg.alpha = {(a["prey"], a["predator"]): a["value"] for a in d.get("alpha", [])}
    cfg.beta = {(b["eater"], b["source"]): b["value"] for b in d.get("beta", [])}
    return cfg


def save_config(cfg: ModelConfig, path: str | Path) -> None:
    Path(path).write_text(yaml.safe_dump(config_to_dict(cfg), allow_unicode=True, sort_keys=False))


def load_config(path: str | Path) -> ModelConfig:
    return config_from_dict(yaml.safe_load(Path(path).read_text()))
