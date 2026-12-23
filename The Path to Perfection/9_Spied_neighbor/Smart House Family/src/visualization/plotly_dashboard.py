"""Интерактивный Plotly-дашборд: состав бетона + график прочности + таймлайн."""

import plotly.graph_objects as go
from plotly.subplots import make_subplots


def build_dashboard(build_result: dict, save_path: str = "dashboard.html") -> str:
    recipe = build_result["recipe"]
    curing = build_result["full_cycle"]["curing"]
    design = build_result["design"]

    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=(
            f"Состав бетона {recipe['grade']} — {recipe['volume_m3']} м³",
            "Набор прочности по дням (%)",
            "Площади по этажам (м²)",
            "Слои заливки (30–50 см)",
        ),
        specs=[[{"type": "bar"}, {"type": "scatter"}], [{"type": "pie"}, {"type": "bar"}]],
    )

    # 1. Состав бетона
    fig.add_trace(
        go.Bar(
            x=["Цемент", "Песок", "Щебень", "Вода"],
            y=[recipe["cement_kg"], recipe["sand_kg"], recipe["gravel_kg"], recipe["water_l"]],
            marker_color=["#7f7f7f", "#e6c229", "#888", "#4a90e2"],
            text=[
                f"{v:,.0f}" for v in [recipe["cement_kg"], recipe["sand_kg"], recipe["gravel_kg"], recipe["water_l"]]
            ],
            textposition="auto",
        ),
        row=1,
        col=1,
    )

    # 2. Прочность
    days = list(curing["strength_schedule"].keys())
    pct = list(curing["strength_schedule"].values())
    fig.add_trace(
        go.Scatter(
            x=days,
            y=pct,
            mode="lines+markers",
            line=dict(color="#27ae60", width=3),
            marker=dict(size=10, color="#27ae60"),
            name="% прочности",
        ),
        row=1,
        col=2,
    )
    fig.add_hline(y=100, line_dash="dash", line_color="gray", row=1, col=2)
    fig.add_annotation(x=7, y=65, text="7 дней — 65%", showarrow=True, arrowhead=2, row=1, col=2)

    # 3. Площади
    fig.add_trace(
        go.Pie(
            labels=["Фундамент", "Стены", "Перекрытия"],
            values=[
                design["breakdown"]["foundation_m3"],
                design["breakdown"]["walls_m3"],
                design["breakdown"]["floors_m3"],
            ],
            hole=0.45,
        ),
        row=2,
        col=1,
    )

    # 4. Слои
    vol = recipe["volume_m3"]
    layers = [min(0.5, vol)] * int(vol / 0.5) + ([vol % 0.5] if vol % 0.5 else [])
    fig.add_trace(
        go.Bar(
            x=[f"Слой {i+1}" for i in range(len(layers))],
            y=layers,
            marker_color="#e67e22",
        ),
        row=2,
        col=2,
    )

    fig.update_layout(
        title=f"🏠 Smart House — {design['floors']} эт., {design['area_m2']} м²",
        height=800,
        showlegend=False,
        template="plotly_white",
    )
    fig.update_yaxes(title_text="кг / л", row=1, col=1)
    fig.update_yaxes(title_text="%", row=1, col=2)
    fig.update_yaxes(title_text="м (толщина слоя)", row=2, col=2)

    fig.write_html(save_path, include_plotlyjs="cdn")
    return save_path
