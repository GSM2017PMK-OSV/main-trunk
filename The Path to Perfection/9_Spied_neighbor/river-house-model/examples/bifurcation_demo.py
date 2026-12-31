import numpy as np
import matplotlib.pyplot as plt
from river_house.config import default_config
from river_house.bifurcation import bifurcation_scan, sensitivity


def main() -> None:
    cfg = default_config()

    scan = bifurcation_scan(cfg)
    values = scan["values"]
    lam = scan["lambda_max"]

    # точка бифуркации — первое пересечение нуля
    sign_change = np.where(np.diff(np.sign(lam)) != 0)[0]
    bif = values[sign_change[0]] if len(sign_change) else None
    print("Точка бифуркации (alpha):", bif)

    plt.figure(figsize=(8, 4))
    plt.plot(values, lam, marker="o")
    plt.axhline(0.0, color="k", lw=0.8)
    if bif is not None:
        plt.axvline(bif, color="r", ls="--", label=f"бифуркация ≈ {bif:.3f}")
        plt.legend()
    plt.xlabel("сила хищничества новичка на уклейку")
    plt.ylabel("λ_max")
    plt.title("Бифуркация: вписывается vs дестабилизирует")
    plt.tight_layout()
    plt.savefig("bifurcation.png", dpi=120)
    plt.close()

    sens = sensitivity(cfg)
    top = sorted(sens["derivatives"].items(), key=lambda kv: abs(kv[1]), reverse=True)[:10]
    print("Топ-10 чувствительностей λ_max:")
    for (name, field), val in top:
        print(f"  {name}.{field}: {val:+.4f}")


if __name__ == "__main__":
    main()
