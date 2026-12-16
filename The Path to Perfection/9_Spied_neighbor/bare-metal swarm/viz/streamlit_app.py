"""Interactive dashboard for the swarm organism."""

import streamlit as st
import numpy as np
import pandas as pd

from swarm.model import Swarm, SwarmConfig
from swarm.quorum import bft_quorum, compromise_probability
from swarm.singularity import SingularityTracker, emergence_probability


st.set_page_config(page_title="Bare-Metal Swarm", layout="wide")
st.title("🐋 Bare-Metal Swarm Organism")
st.caption("Terminator + Predator + Whale — distributed bare-metal organism")

# Sidebar controls
st.sidebar.header("Configuration")
n_nodes = st.sidebar.slider("Nodes (N)", 3, 10000, 1000, step=1)
p_comp = st.sidebar.slider("Compromise prob / node", 0.0, 0.5, 0.01, step=0.001)
tps_max = st.sidebar.slider("Max tok/s per node", 50.0, 200.0, 166.0, step=1.0)

cfg = SwarmConfig(n_nodes=n_nodes, tokens_per_sec_max=tps_max)

# Metrics
col1, col2, col3, col4 = st.columns(4)
col1.metric("Nodes", f"{n_nodes}")
col2.metric("BFT quorum", f"{bft_quorum(n_nodes)}")
col3.metric("P(compromise)", f"{compromise_probability(n_nodes, p_comp):.3e}")
col4.metric("Emergence", f"{emergence_probability(n_nodes):.3f}")

# Throughput sim
st.subheader("Throughput")
s = Swarm.create(cfg)
rng = np.random.default_rng(0)
rows = []
for _ in range(50):
    s.step(rng=rng)
    rows.append({"t": s.generation, "total_tps": s.total_throughput()})
df = pd.DataFrame(rows)
st.line_chart(df.set_index("t"))

# Singularity
st.subheader("Singularity curve")
tracker = SingularityTracker(t0=0.0, k=1.0, tc=100.0)
ts = np.linspace(0, 95, 200)
cs = [tracker.capability(float(t)) for t in ts]
st.line_chart(pd.DataFrame({"t": ts, "capability": cs}).set_index("t"))

st.caption("Bare-metal. No Linux. No OS. No CUDA. Just math.")
