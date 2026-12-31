from river_house.config import default_config
from river_house.multiagent import (
    MultiAgentConfig, default_agents, run_multiagent, rule_policy
)


def main() -> None:
    cfg = default_config()

    # кастомная политика: окунь предаёт чаще, сом — почти никогда
    def okun_policy(obs):
        return 1 if obs["p"] > 0.3 else 0

    def som_policy(obs):
        return 0

    agents = default_agents(cfg)
    agents["okun"].policy = okun_policy
    agents["som"].policy = som_policy

    mac = MultiAgentConfig(base=cfg, agents=agents, steps=200, seed=42)
    out = run_multiagent(mac)
    print("Финальные биомассы:", dict(zip(
        out["final_state"].names, out["final_state"].n.round(2)
    )))
    print("Финальные стратегии:", dict(zip(
        out["final_state"].names, out["final_state"].strategy
    )))


if __name__ == "__main__":
    main()
