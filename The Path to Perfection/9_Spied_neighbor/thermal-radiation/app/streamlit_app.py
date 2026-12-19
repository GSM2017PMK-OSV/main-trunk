"""Streamlit-демо: интерактивное исследование теплового излучения.

Запуск: streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import numpy as np
import streamlit as st
import plotly.graph_objects as go

from thermal_radiation import planck, wien, rayleigh_jeans, stefan_boltzmann
from thermal_radiation import integrals, statistics
from thermal_radiation.limits import regime, relative_error_planck_vs_rj


st.set_page_config(page_title="Тепловое излучение", layout="wide")
st.title("🔥 Тепловое излучение: Вин → Планк → квантовый предел")

# --- Сайдбар ---
with st.sidebar:
    st.header("Параметры")
    T = st.slider("Температура, К", 100, 20000, 5778, step=50)
    lam_min = st.slider("λ min, нм", 50, 500, 100)
    lam_max = st.slider("λ max, нм", 1000, 10000, 3000)
    log_y = st.checkbox("Логарифмическая ось Y", value=False)
    show_limits = st.checkbox("Показать Вина и Рэлея—Джинса", value=True)

lam = np.linspace(lam_min, lam_max, 1500) * 1e-9

# --- Спектр ---
B_planck = planck.B_lambda(lam, T)
B_wien = planck.B_lambda(lam, T)  # для сравнения через ν
B_rj = rayleigh_jeans.B_lambda_rj(lam, T)

fig = go.Figure()
fig.add_trace(go.Scatter(x=lam * 1e9, y=B_planck, mode="lines", name="Планк"))
if show_limits:
    fig.add_trace(go.Scatter(x=lam * 1e9, y=B_rj, mode="lines",
                             name="Рэлей—Джинс", line=dict(dash="dash", color="red")))
fig.update_layout(
    title=f"Спектр абсолютно чёрного тела, T = {T} K",
    xaxis_title="λ, нм",
    yaxis_title="B(λ,T)",
    yaxis_type="log" if log_y else "linear",
    height=500,
)
st.plotly_chart(fig, use_container_width=True)

# --- Ключевые величины ---
col1, col2, col3, col4 = st.columns(4)
col1.metric("λ_max, нм", f"{planck.peak_wavelength(T) * 1e9:.1f}")
col2.metric("ν_max, ТГц", f"{planck.peak_frequency(T) / 1e12:.1f}")
col3.metric("M(T), МВт/м²", f"{stefan_boltzmann.energy_luminosity(T) / 1e6:.3f}")
col4.metric("Средняя E фотона, эВ",
            f"{integrals.mean_photon_energy(T) / 1.602176634e-19:.3f}")

# --- Режим ---
st.subheader("Режим излучения")
nu_probe = float(st.slider("Частота для проверки, ТГц", 1.0, 10000.0, 500.0)) * 1e12
reg = regime(nu_probe, T)
x = statistics.degeneracy_parameter(nu_probe, T)
err_rj = float(relative_error_planck_vs_rj(nu_probe, T))
st.write(f"**x = hν/kT = {x:.3e}** → режим: **{reg}**")
st.write(f"Относительная ошибка Рэлея—Джинса: **{err_rj:.2e}**")

if reg == "classical":
    st.success("Классический режим: Планк ≈ Рэлей—Джинс (принцип соответствия).")
elif reg == "quantum":
    st.info("Квантовый режим: Планк ≈ Вин.")
else:
    st.warning("Переходный режим: нужна полная формула Планка.")
