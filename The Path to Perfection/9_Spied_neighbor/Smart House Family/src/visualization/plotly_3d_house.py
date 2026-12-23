"""3D-визуализация дома + анимация заливки бетона (Plotly)."""

import numpy as np
import plotly.graph_objects as go


def _box(x0, y0, z0, dx, dy, dz, color, name, opacity=1.0):
    """Создаёт меш-куб (6 граней)."""
    xs = [x0, x0 + dx, x0 + dx, x0, x0, x0, x0 + dx, x0 + dx, x0 + dx, x0 + dx, x0, x0]
    ys = [y0, y0, y0 + dy, y0 + dy, y0, y0, y0, y0 + dy, y0 + dy, y0, y0 + dy, y0 + dy]
    zs = [z0, z0, z0, z0, z0, z0 + dz, z0 + dz, z0 + dz, z0, z0 + dz, z0 + dz, z0]
    return go.Mesh3d(
        x=xs,
        y=ys,
        z=zs,
        i=[0, 0, 0, 1, 4, 4, 6, 6, 0, 2, 4, 5],
        j=[1, 2, 4, 2, 5, 7, 7, 2, 1, 3, 5, 6],
        k=[2, 3, 5, 5, 6, 6, 3, 3, 5, 7, 6, 7],
        color=color,
        opacity=opacity,
        name=name,
        flatshading=True,
        showscale=False,
    )


def build_3d_house(build_result: dict, save_path: str = "house3d.html") -> str:
    design = build_result["design"]
    floors = design["floors"]
    area = design["area_m2"]

    # пропорции: √area × √area × 3м на этаж
    side = np.sqrt(area)
    floor_height = 3.0

    fig = go.Figure()

    # 1. Фундамент (серый)
    fig.add_trace(_box(-0.5, -0.5, -0.5, side + 1, side + 1, 0.5, "#555", "Фундамент"))

    # 2. Этажи (стены + перекрытие)
    for f in range(floors):
        z = f * floor_height
        color = "#f4d03f" if f % 2 == 0 else "#eb984e"
        fig.add_trace(_box(0, 0, z, side, side, floor_height, color, f"Этаж {f+1}", opacity=0.55))

    # 3. Крыша (пирамида)
    roof_z = floors * floor_height
    peak_h = 2.0
    fig.add_trace(
        go.Mesh3d(
            x=[0, side, side, 0, side / 2],
            y=[0, 0, side, side, side / 2],
            z=[roof_z, roof_z, roof_z, roof_z, roof_z + peak_h],
            i=[0, 1, 2, 3],
            j=[1, 2, 3, 0],
            k=[4, 4, 4, 4],
            color="#c0392b",
            opacity=0.9,
            name="Крыша",
            flatshading=True,
            showscale=False,
        )
    )

    # 4. АНИМАЦИЯ ЗАЛИВКИ БЕТОНА
    vol = build_result["recipe"]["volume_m3"]
    total_h = 0.5 + floors * floor_height  # высота "заливки" (условно)
    frames = []
    steps_n = 20
    for k in range(1, steps_n + 1):
        h = total_h * k / steps_n
        frames.append(
            go.Frame(
                data=[_box(-0.5, -0.5, -0.5, side + 1, side + 1, h, "#a0a0a0", "Бетон", opacity=0.9)],
                name=str(k),
            )
        )

    fig.add_trace(_box(-0.5, -0.5, -0.5, side + 1, side + 1, 0.1, "#a0a0a0", "Бетон", opacity=0.9))
    fig.frames = frames

    fig.update_layout(
        title=f"🏠 3D-дом {floors} эт., {area} м² — заливка {vol} м³ бетона",
        scene=dict(
            xaxis_title="X (м)",
            yaxis_title="Y (м)",
            zaxis_title="Z (м)",
            aspectmode="data",
            camera=dict(eye=dict(x=1.6, y=1.6, z=1.2)),
        ),
        updatemenus=[
            dict(
                type="buttons",
                showactive=False,
                x=0.05,
                y=1.15,
                buttons=[
                    dict(
                        label="▶ Залить бетон",
                        method="animate",
                        args=[
                            None,
                            dict(frame=dict(duration=80, redraw=True), fromcurrent=True, transition=dict(duration=0)),
                        ],
                    ),
                    dict(
                        label="⏸ Пауза",
                        method="animate",
                        args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")],
                    ),
                ],
            )
        ],
        height=800,
        margin=dict(l=0, r=0, t=80, b=0),
    )

    fig.write_html(save_path, include_plotlyjs="cdn")
    return save_path
