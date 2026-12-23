"""Интерактивные графики (plotly). Требует: pip install plotly."""

import numpy as np
from thermal_radiation import planck, rayleigh_jeans


def build_planck_figure(T=5778.0):
    """Строит интерактивный график Планка (λ) с ползунком температуры."""
    try:
        import plotly.graph_objects as go
    except ImportError as e:
        raise ImportError("Установите plotly: pip install plotly") from e

    lam = np.linspace(1e-7, 3e-6, 1500)

    fig = go.Figure()
    for Tt in [3000, 4000, 5000, 5778, 7000]:
        fig.add_trace(
            go.Scatter(
                x=lam * 1e9,
                y=planck.B_lambda(lam, Tt),
                mode="lines",
                name=f"Планк T={Tt} K",
            )
        )
    fig.add_trace(
        go.Scatter(
            x=lam * 1e9,
            y=rayleigh_jeans.B_lambda_rj(lam, T),
            mode="lines",
            name=f"Рэлей—Джинс T={T} K",
            line=dict(dash="dash", color="red"),
        )
    )
    fig.update_layout(
        title="Спектры теплового излучения",
        xaxis_title="λ, нм",
        yaxis_title="B(λ,T)",
        yaxis_type="log",
    )
    return fig


def show(T=5778.0):
    fig = build_planck_figure(T)
    fig.show()


if __name__ == "__main__":
    show()
