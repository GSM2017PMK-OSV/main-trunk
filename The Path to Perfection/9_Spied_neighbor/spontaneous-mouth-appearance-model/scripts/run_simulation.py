"""Прогон сводной модели и вывод результатов."""

from smam. import run_full_model
from smam.config import ModelConfig


def main() -> None:
    cfg = ModelConfig()
    res = run_full_model(cfg)
    ("═" * 60)
    ("  SMAM — Spontaneous Mouth Appearance Model")
    ("═" * 60)
    (f"P_тунн         = {res.p_tunnel:.3e}")
    (f"ΔS (Дж/К)      = {res.entropy:.3e}")
    (f"τ_акуст (с)    = {res.acoustic_duration:.3e}")
    (f"τ_декогер (с)  = {res.tau_decoherence:.3e}")
    (f"R0             = {res.R0:.3f}")
    (f"E_Ландауэр (Дж)= {res.landauer:.3e}")
    (f"«Не успели»    = {res.not_in_time}")
    ("═" * 60)


if __name__ == "__main__":
    main()
