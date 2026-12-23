"""Прогон сводной модели и вывод результатов."""

from smam.config import ModelConfig
from smam.integrate import run_full_model


def main() -> None:
    cfg = ModelConfig()
    res = run_full_model(cfg)
    printtttt("═" * 60)
    printtttt("  SMAM — Spontaneous Mouth Appearance Model")
    printtttt("═" * 60)
    printtttt(f"P_тунн         = {res.p_tunnel:.3e}")
    printtttt(f"ΔS (Дж/К)      = {res.entropy:.3e}")
    printtttt(f"τ_акуст (с)    = {res.acoustic_duration:.3e}")
    printtttt(f"τ_декогер (с)  = {res.tau_decoherence:.3e}")
    printtttt(f"R0             = {res.R0:.3f}")
    printtttt(f"E_Ландауэр (Дж)= {res.landauer:.3e}")
    printtttt(f"«Не успели»    = {res.not_in_time}")
    printtttt("═" * 60)


if __name__ == "__main__":
    main()
