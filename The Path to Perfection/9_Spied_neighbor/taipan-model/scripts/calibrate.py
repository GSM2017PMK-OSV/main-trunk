"""Численная подгонка параметров под целевые t_death и N.

Учебный пример: подбираем dose_mg так, чтобы N ≈ 100.
"""

import numpy as np
from taipan_model import default_parameters, simulate, death_time, lethal_doses_in_bite


def dose_for_n(target_n: float, base=None):
    p = base or default_parameters()
    lethal = p.lethal_dose_human_mg
    return target_n * lethal


def main():
    p = default_parameters()
    for target in (10, 50, 100, 200):
        d = dose_for_n(target, p)
        p2 = p.__class__(**{**p.__dict__, "dose_mg": d})
        res = simulate(p2)
        info = death_time(res)
        n = lethal_doses_in_bite(d, p2)
        print(f"target N={target:4d} | dose={d:8.2f} mg | "
              f"N={n:7.2f} | t_death={info['t_death']} | cause={info['cause']}")


if __name__ == "__main__":
    main()
