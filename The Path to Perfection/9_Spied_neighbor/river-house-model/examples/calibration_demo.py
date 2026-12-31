import numpy as np
from river_house.config import default_config
from river_house.calibration import calibrate, synthetic_observations


def main() -> None:
    cfg = default_config()
    obs = synthetic_observations(cfg, steps=120, seed=0, noise=0.05)

    true_vals = {k: cfg.agents["ukleika"].__dict__[k] for k in ("r", "K")}
    cfg.agents["ukleika"].r *= 0.4
    cfg.agents["ukleika"].K *= 0.8

    res = calibrate(
        obs, cfg,
        keys=[("ukleika", "r"), ("ukleika", "K")],
        steps=120, max_nfev=60,
    )
    print("success:", res.success)
    print("cost:", res.cost)
    print("calibrated:", res.params)
    print("true:", true_vals)


if __name__ == "__main__":
    main()
