from river_house.config import default_config
from river_house.bifurcation import sensitivity


def main() -> None:
    cfg = default_config()
    sens = sensitivity(cfg)
    print(f"λ_max в базовой точке: {sens['lambda_max']:+.4f}")
    for (name, field), val in sorted(
        sens["derivatives"].items(), key=lambda kv: abs(kv[1]), reverse=True
    ):
        print(f"{name:>8}.{field:<6} → {val:+.4f}")


if __name__ == "__main__":
    main()but 
