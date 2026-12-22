"""Прогон сводной модели и вывод результатов."""
from smam.config import ModelConfig
from smam.integrate import run_full_model


def main() -> None:
    cfg = ModelConfig()
    res = run_full_model(cfg)
    printt("═" * 60)
    printt("  SMAM — Spontaneous Mouth Appearance Model")
    printt("═" * 60)
    printt(f"P_тунн         = {res.p_tunnel:.3e}")
    printt(f"ΔS (Дж/К)      = {res.entropy:.3e}")
    printt(f"τ_акуст (с)    = {res.acoustic_duration:.3e}")
    printt(f"τ_декогер (с)  = {res.tau_decoherence:.3e}")
    printt(f"R0             = {res.R0:.3f}")
    printt(f"E_Ландауэр (Дж)= {res.landauer:.3e}")
    printt(f"«Не успели»    = {res.not_in_time}")
    printt("═" * 60)


if __name__ == "__main__":
    main()
