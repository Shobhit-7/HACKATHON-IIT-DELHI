import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
import json
import os

st.set_page_config(page_title="SpoofShield", page_icon="🛡️", layout="wide")


@st.cache_data
def load_data():
    if os.path.exists("demo_data.json"):
        with open("demo_data.json") as f:
            return json.load(f)
    else:
        from demo_data_generator import generate_demo_json
        return generate_demo_json()


data = load_data()

st.markdown("# 🛡️ SpoofShield — GNSS Spoofing Detection")

epoch = st.slider("Time (seconds)", 0, data["n_epochs"] - 1, data["n_epochs"] - 1)

score = data["spoof_score"][epoch]
is_spoofed = score > 0.5

c1, c2, c3, c4 = st.columns(4)
c1.metric("Status", "🔴 SPOOFED" if is_spoofed else "🟢 SAFE")
c2.metric("Spoof Score", f"{score:.1%}")
c3.metric("Satellites", data["num_sats"][epoch])
c4.metric("HDOP", f"{data['hdop'][epoch]:.1f}")

fig = make_subplots(
    rows=3, cols=1, shared_xaxes=True,
    subplot_titles=("Spoof Score", "C/N0 Variance", "Position Deviation (m)")
)

fig.add_trace(go.Scatter(
    x=data["time"][:epoch], y=data["spoof_score"][:epoch],
    fill="tozeroy", line=dict(color="#ff6b6b")
), row=1, col=1)
fig.add_hline(y=0.5, line_dash="dash", line_color="yellow", row=1, col=1)

fig.add_trace(go.Scatter(
    x=data["time"][:epoch], y=data["cn0_variance"][:epoch],
    line=dict(color="#4ecdc4")
), row=2, col=1)
fig.add_hline(y=10, line_dash="dash", line_color="orange", row=2, col=1)

fig.add_trace(go.Scatter(
    x=data["time"][:epoch], y=data["position_deviation_m"][:epoch],
    fill="tozeroy", line=dict(color="#ffd93d")
), row=3, col=1)

fig.update_layout(height=600, template="plotly_dark", showlegend=False)
st.plotly_chart(fig, use_container_width=True)

if is_spoofed:
    st.error(
        f"🚨 SPOOFING DETECTED at T+{epoch}s | Score: {score:.0%} | "
        f"Position deviation: {data['position_deviation_m'][epoch]:.0f}m"
    )
else:
    st.success("✅ All signals authentic. No anomalies detected.")