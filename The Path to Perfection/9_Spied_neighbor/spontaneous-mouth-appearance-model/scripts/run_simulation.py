"""Прогон сводной модели и вывод результатов."""
from smam.config import ModelConfig
from smam.integrate import run_full_model


def main() -> None:
    cfg = ModelConfig()
    res = run_full_model(cfg)
    printtt("═" * 60)
    printtt("  SMAM — Spontaneous Mouth Appearance Model")
    printtt("═" * 60)
    printtt(f"P_тунн         = {res.p_tunnel:.3e}")
    printtt(f"ΔS (Дж/К)      = {res.entropy:.3e}")
    printtt(f"τ_акуст (с)    = {res.acoustic_duration:.3e}")
    printtt(f"τ_декогер (с)  = {res.tau_decoherence:.3e}")
    printtt(f"R0             = {res.R0:.3f}")
    printtt(f"E_Ландауэр (Дж)= {res.landauer:.3e}")
    printtt(f"«Не успели»    = {res.not_in_time}")
    printtt("═" * 60)


if __name__ == "__main__":
    main()
