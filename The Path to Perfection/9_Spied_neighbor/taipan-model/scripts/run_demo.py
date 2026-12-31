"""Демонстрационный прогон модели."""

import os
from taipan_model import (
    default_parameters,
    simulate,
    death_time,
    lethal_doses_in_bite,
)
from taipan_model.plotting import plot_all


def main():
    p = default_parameters()
    res = simulate(p)
    info = death_time(res)
    n = lethal_doses_in_bite(p.dose_mg, p)

    print(f"dose_mg = {p.dose_mg}")
    print(f"N (lethal doses in bite) = {n:.1f}")
    print(f"t_death = {info['t_death']} min, cause = {info['cause']}")
    print(f"details = {info['details']}")

    os.makedirs("outputs", exist_ok=True)
    plot_all(res, save_path="outputs/model.png")
    print("Saved outputs/model.png")


if __name__ == "__main__":
    main()
