"""Gradio-альтернатива Streamlit-демо.

Запуск: python app/gradio_app.py
"""

from __future__ import annotations

import numpy as np
import gradio as gr

from thermal_radiation import planck, rayleigh_jeans, stefan_boltzmann
from thermal_radiation import integrals, statistics


def plot_spectrum(T, lam_min, lam_max, log_y):
    import matplotlib.pyplot as plt
    lam = np.linspace(lam_min, lam_max, 1000) * 1e-9
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(lam * 1e9, planck.B_lambda(lam, T), label="Планк")
    ax.plot(lam * 1e9, rayleigh_jeans.B_lambda_rj(lam, T),
            "--", label="Рэлей—Джинс")
    ax.set_xlabel("λ, нм")
    ax.set_ylabel("B(λ,T)")
    ax.set_title(f"T = {T} K")
    if log_y:
        ax.set_yscale("log")
    ax.legend()
    ax.grid(alpha=0.3)
    return fig


def metrics(T):
    return {
        "λ_max, нм": f"{planck.peak_wavelength(T) * 1e9:.1f}",
        "ν_max, ТГц": f"{planck.peak_frequency(T) / 1e12:.1f}",
        "M(T), МВт/м²": f"{stefan_boltzmann.energy_luminosity(T) / 1e6:.3f}",
        "⟨E⟩, эВ": f"{integrals.mean_photon_energy(T) / 1.602176634e-19:.3f}",
    }


with gr.Blocks(title="Тепловое излучение") as demo:
    gr.Markdown("# 🔥 Тепловое излучение: Планк и пределы")
    with gr.Row():
        T = gr.Slider(100, 20000, value=5778, step=50, label="Температура, К")
        lam_min = gr.Slider(50, 500, value=100, label="λ min, нм")
        lam_max = gr.Slider(1000, 10000, value=3000, label="λ max, нм")
        log_y = gr.Checkbox(label="Лог. ось Y")
    plot = gr.Plot()
    out = gr.JSON(label="Ключевые величины")

    inputs = [T, lam_min, lam_max, log_y]
    T.change(plot_spectrum, inputs, plot)
    T.change(metrics, T, out)
    demo.load(plot_spectrum, inputs, plot)
    demo.load(metrics, T, out)

if __name__ == "__main__":
    demo.launch()
