"""Прогон сводной модели и вывод результатов."""
from smam.config import ModelConfig
from smam.integrate import run_full_model


def main() -> None:
    cfg = ModelConfig()
    res = run_full_model(cfg)
    print("═" * 60)
    print("  SMAM — Spontaneous Mouth Appearance Model")
    print("═" * 60)
    print(f"P_тунн         = {res.p_tunnel:.3e}")
    print(f"ΔS (Дж/К)      = {res.entropy:.3e}")
    print(f"τ_акуст (с)    = {res.acoustic_duration:.3e}")
    print(f"τ_декогер (с)  = {res.tau_decoherence:.3e}")
    print(f"R0             = {res.R0:.3f}")
    print(f"E_Ландауэр (Дж)= {res.landauer:.3e}")
    print(f"«Не успели»    = {res.not_in_time}")
    print("═" * 60)


if __name__ == "__main__":
    main()
