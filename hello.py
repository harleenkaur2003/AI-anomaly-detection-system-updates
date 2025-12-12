import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import time

st.set_page_config(page_title="Smart Home Energy Monitor", layout="wide")
st.title("⚡ Smart Home Energy Anomaly Detection Dashboard")
st.write("Real-time simulation of smart-meter readings with AI-based anomaly detection.")

# ---------------- Data ----------------
@st.cache_data
def generate_data(n_points=96, seed=42):
    np.random.seed(seed)
    time_stamps = pd.date_range(
        datetime.now().replace(hour=0, minute=0, second=0, microsecond=0),
        periods=n_points,
        freq="15min"
    )
    # base synthetic series (~220W with noise)
    energy = np.random.normal(loc=220, scale=25, size=n_points)

    if n_points >= 70:
        energy[20] += 140  # spike
        energy[65] -= 90   # drop

    df = pd.DataFrame({"timestamp": time_stamps, "energy": energy})
    return df

df = generate_data()

# ---------------- Model (Edge/Cloud layer) ----------------
model = IsolationForest(contamination=0.03, random_state=42)
pred = model.fit_predict(df[["energy"]])  # -1 = anomaly, 1 = normal
df["pred"] = pred
df["is_anomaly"] = df["pred"] == -1
df["anomaly_flag"] = np.where(df["is_anomaly"], "Anomaly", "Normal")

# ---------------- Plot ----------------
base = px.line(
    df, x="timestamp", y="energy",
    title="Energy Consumption Over Time (Red = Anomaly)"
)
base.update_traces(line=dict(color="royalblue"), name="Energy")

anom = df[df["is_anomaly"]]
base.add_trace(go.Scatter(
    x=anom["timestamp"], y=anom["energy"],
    mode="markers",
    marker=dict(size=10, color="red"),
    name="Anomaly"
))

st.plotly_chart(base, use_container_width=True)

# ---------------- Key metrics ----------------
col1, col2 = st.columns(2)
col1.metric("Average Power (W)", f"{df['energy'].mean():.2f}")
col2.metric("Anomalies Detected", int(df["is_anomaly"].sum()))

# ---------------- Table ----------------
st.subheader("📋 Latest Readings")
st.dataframe(
    df[["timestamp", "energy", "is_anomaly", "anomaly_flag"]]
      .tail(10)
      .reset_index(drop=True)
)

# ---------------- Live simulation ticker ----------------
st.subheader("🕒 Live Monitoring (simulated)")
placeholder = st.empty()

for _ in range(10):
    new_value = float(np.random.normal(220, 25))
    current_time = datetime.now().strftime("%H:%M:%S")
    live_pred = model.predict(pd.DataFrame({"energy": [new_value]}))[0]
    is_anom = live_pred == -1

    status = "⚠️ Anomaly Detected!" if is_anom else "Normal"
    color = "red" if is_anom else "green"

    placeholder.markdown(
        f"**Time:** {current_time} | **Reading:** {new_value:.2f} W | "
        f"**Status:** <span style='color:{color}'>{status}</span>",
        unsafe_allow_html=True,
    )
    time.sleep(2)
