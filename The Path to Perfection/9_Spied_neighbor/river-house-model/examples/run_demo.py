from river_house.config import default_config, AgentSpec
from river_house.simulate import simulate, simulate_with_newcomer
from river_house.newcomer import NewcomerSpec
from viz.plots import plot_dynamics, plot_zones


def main() -> None:
    cfg = default_config()
    result = simulate(cfg, steps=500)
    names = list(cfg.agents.keys())

    print("Итоговая иерархия:", result["order"])
    print("Финальная биомасса:", dict(zip(names, result["final_state"].n.round(2))))

    plot_dynamics(result["history"], names)
    plot_zones(result["history"], names, cfg.zones)

    # предсказание для новичка — налима
    burbot = NewcomerSpec(
        name="burbot",
        spec=AgentSpec("burbot", r=0.1, K=15, gamma=0.6, delta=0.02, lam=0.02,
                       mu=0.2, nu=0.05, chi=0.05, eta=1.2, home=1, discount=0.85),
        alpha_to={"ukleika": 0.02, "okun": 0.01},
        alpha_from={"som": 0.005, "shchuka": 0.01},
    )
    pred = simulate_with_newcomer(cfg, burbot)["prediction"]
    print("Предсказание для налима:", pred)


if __name__ == "__main__":
    main()
