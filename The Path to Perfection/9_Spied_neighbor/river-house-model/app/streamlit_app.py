import numpy as np
import streamlit as st
import matplotlib.pyplot as plt

from river_house.config import default_config, AgentSpec
from river_house.simulate import simulate
from river_house.newcomer import NewcomerSpec, predict_newcomer
from river_house.bifurcation import bifurcation_scan, max_real_eigenvalue, numerical_jacobian
from river_house.hierarchy import order


st.set_page_config(page_title="River House Model", layout="wide")
st.title("River House Model — интерактивный дашборд")

with st.sidebar:
    st.header("Параметры симуляции")
    steps = st.slider("Шагов", 50, 2000, 500, 50)
    seed = st.number_input("Seed", 0, 10_000, 42)
    st.header("Новичок")
    nc_name = st.text_input("Имя", "burbot")
    nc_r = st.slider("r", 0.01, 1.0, 0.1)
    nc_K = st.slider("K", 5, 100, 15)
    nc_chi = st.slider("chi (паника)", 0.0, 1.0, 0.05)
    nc_discount = st.slider("discount", 0.0, 1.0, 0.85)
    nc_alpha_to = st.slider("alpha_to (ест уклейку)", 0.0, 0.1, 0.02)

cfg = default_config()
cfg.seed = int(seed)

result = simulate(cfg, steps=int(steps))
state = result["final_state"]
names = list(cfg.agents.keys())

col1, col2 = st.columns(2)
with col1:
    st.subheader("Иерархия доминирования")
    st.write(order(state))
    st.subheader("Финальная биомасса")
    st.bar_chart({n: float(v) for n, v in zip(names, state.n)})

with col2:
    st.subheader("Динамика страха")
    hist = result["history"]
    p = np.array(hist["p"])
    t = np.array(hist["t"])
    fig, ax = plt.subplots(figsize=(6, 3))
    for i, name in enumerate(names):
        ax.plot(t, p[:, i], label=name)
    ax.legend(fontsize=8)
    st.pyplot(fig)

st.subheader("Прогноз для новичка")
nc = NewcomerSpec(
    name=nc_name,
    spec=AgentSpec(nc_name, r=nc_r, K=nc_K, gamma=0.6, delta=0.02, lam=0.01,
                   mu=0.2, nu=0.05, chi=nc_chi, eta=1.2, home=1, discount=nc_discount),
    alpha_to={"ukleika": nc_alpha_to},
    alpha_from={"som": 0.005, "shchuka": 0.01},
)
pred = predict_newcomer(cfg, state, nc)
st.json(pred)

st.subheader("Бифуркация: λ_max от силы хищничества")
scan = bifurcation_scan(cfg, values=np.linspace(0.0, 0.1, 21))
fig2, ax2 = plt.subplots(figsize=(7, 3))
ax2.plot(scan["values"], scan["lambda_max"], marker="o")
ax2.axhline(0.0, color="k", lw=0.8)
ax2.set_xlabel("alpha_to")
ax2.set_ylabel("λ_max")
st.pyplot(fig2)
