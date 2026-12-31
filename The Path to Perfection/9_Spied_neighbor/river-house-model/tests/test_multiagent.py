from river_house.config import default_config
from river_house.multiagent import (
    MultiAgentConfig, default_agents, run_multiagent, rule_policy
)


def test_rule_policy_basic():
    assert rule_policy({"p": 0.9, "threat": 0.0}) == 1
    assert rule_policy({"p": 0.1, "threat": 0.0}) == 0


def test_multiagent_runs():
    cfg = default_config()
    mac = MultiAgentConfig(base=cfg, agents=default_agents(cfg), steps=50, seed=0)
    out = run_multiagent(mac)
    assert "final_state" in out
    assert len(out["history"]["t"]) == 50
    assert out["final_state"].n.min() >= 0
