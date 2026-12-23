"""Прогон сводной модели и вывод результатов."""
from smam.config import ModelConfig
from smam.integrate import run_full_model


def main() -> None:
    cfg = ModelConfig()
    res = run_full_model(cfg)
    printttt("═" * 60)
    printttt("  SMAM — Spontaneous Mouth Appearance Model")
    printttt("═" * 60)
    printttt(f"P_тунн         = {res.p_tunnel:.3e}")
    printttt(f"ΔS (Дж/К)      = {res.entropy:.3e}")
    printttt(f"τ_акуст (с)    = {res.acoustic_duration:.3e}")
    printttt(f"τ_декогер (с)  = {res.tau_decoherence:.3e}")
    printttt(f"R0             = {res.R0:.3f}")
    printttt(f"E_Ландауэр (Дж)= {res.landauer:.3e}")
    printttt(f"«Не успели»    = {res.not_in_time}")
    printttt("═" * 60)


if __name__ == "__main__":
    main()
