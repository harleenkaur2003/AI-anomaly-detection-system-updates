#   main.py

"""
Main application file for Smart Home Energy Anomaly Detection Dashboard
Streamlit dashboard with real-time anomaly detection using Isolation Forest and LSTM
"""

import os
import time
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import IsolationForest
import warnings

warnings.filterwarnings('ignore')

# Import modules
from db import (
    ensure_schema, log_readings, log_single_reading,
    fetch_recent_readings, fetch_email_logs, fetch_historical_data
)
from model import (
    detect_pattern_deviations, predict_with_lstm, load_lstm_model,
    load_iso_forest_model, LSTM_MODEL_PATH, LSTM_SCALER_PATH, ISO_FOREST_PATH
)
from smtp import send_anomaly_report
from auth import (
    signup_user, signin_user, verify_email_token
)


def generate_data(n_points=96, seed=42):
    """Generate simulated energy consumption data."""
    time_stamps = pd.date_range(
        datetime.now().replace(hour=0, minute=0, second=0, microsecond=0),
        periods=n_points,
        freq="15min"
    )
    # This will now be a different random series on every app rerun
    energy = np.random.normal(loc=220, scale=25, size=n_points)
    
    # ... keep the injected anomalies for demonstration ...
    if n_points >= 70:
        energy[20] += 140  # spike
        energy[65] -= 90   # drop

    df = pd.DataFrame({"timestamp": time_stamps, "energy": energy})
    return df


def run_dashboard(user_email: str | None = None) -> None:
    """Main dashboard function."""
    # ---------------- UI setup ----------------
    st.title("⚡ Smart Home Energy Anomaly Detection Dashboard")
    st.write("Real-time simulation of smart-meter readings with **Hybrid AI-based anomaly detection** (LSTM + Isolation Forest).")
    
    # Hybrid approach info
    with st.expander("ℹ️ About Hybrid Detection Approach", expanded=False):
        st.markdown("""
        **Hybrid Approach: LSTM + Isolation Forest**
        
        This system uses two complementary AI models working together:
        
        - **🌲 Isolation Forest**: Detects statistical outliers based on energy consumption patterns
        - **🧠 LSTM (Long Short-Term Memory)**: Learns temporal patterns and detects deviations from expected behavior
        
        **How it works:**
        1. Train both models once using the training script: `python train_models.py`
        2. Models are saved locally and automatically loaded on startup
        3. Both models analyze incoming data independently
        4. An anomaly is flagged if **either** model detects it (OR logic)
        5. This hybrid approach provides better coverage and reduces false negatives
        
        **Benefits:**
        - Isolation Forest catches sudden spikes/drops
        - LSTM catches subtle pattern deviations over time
        - Combined approach is more robust than either method alone
        """)
    
    # ---------------- Hybrid Model Management ----------------
    st.sidebar.markdown("---")
    st.sidebar.subheader("🤖 Hybrid Model Status")
    
    # Check if model files exist
    import os
    lstm_file_exists = os.path.exists(LSTM_MODEL_PATH) and os.path.exists(LSTM_SCALER_PATH)
    iso_file_exists = os.path.exists(ISO_FOREST_PATH)
    
    # Load both models
    lstm_model, lstm_scaler = load_lstm_model()
    iso_model = load_iso_forest_model()
    
    # Display model status
    col1, col2 = st.sidebar.columns(2)
    with col1:
        if lstm_model is not None:
            st.success("✅ LSTM")
        elif lstm_file_exists:
            st.error("❌ LSTM (Load Failed)")
        else:
            st.warning("⚠️ LSTM")
    with col2:
        if iso_model is not None:
            st.success("✅ ISO")
        elif iso_file_exists:
            st.error("❌ ISO (Load Failed)")
        else:
            st.warning("⚠️ ISO")
    
    # Training instructions
    if lstm_model is None or iso_model is None:
        st.sidebar.markdown("---")
        if lstm_file_exists or iso_file_exists:
            st.sidebar.error("""
            **⚠️ Model files exist but failed to load!**
            
            This is usually a TensorFlow/Keras version compatibility issue.
            
            **Solution:**
            1. Delete the `models/` folder
            2. Run: `python train_models.py` to retrain with current TensorFlow version
            3. Refresh this page
            
            The models need to be retrained with your current TensorFlow installation.
            """)
        else:
            st.sidebar.info("""
            **📚 Models not trained yet!**
            
            To train models:
            1. Run: `python train_models.py`
            2. Refresh this page
            
            Models will be saved in `models/` directory.
            """)

    # ---------------- Data ----------------
    batch_id = st.session_state.setdefault("run_batch_id", datetime.now().isoformat())
    initial_logged = st.session_state.get("initial_logged", False)
    df = generate_data()

    # ---------------- Hybrid Model Detection (Edge/Cloud layer) ----------------
    # Isolation Forest predictions
    df["is_anomaly_iso"] = False
    if iso_model is not None:
        try:
            pred = iso_model.predict(df[["energy"]])  # -1 = anomaly, 1 = normal
            df["is_anomaly_iso"] = pred == -1
        except Exception as e:
            st.warning(f"Isolation Forest prediction error: {e}")
    else:
        # Fallback: train a temporary model if no saved model exists
        temp_iso = IsolationForest(contamination=0.03, random_state=42)
        pred = temp_iso.fit_predict(df[["energy"]])
        df["is_anomaly_iso"] = pred == -1
        st.sidebar.warning("⚠️ Using temporary Isolation Forest. Train a model for better results.")
    
    # LSTM predictions if model is available
    df["is_anomaly_lstm"] = False
    df["lstm_predicted"] = np.nan
    df["lstm_error"] = np.nan
    
    if lstm_model is not None and lstm_scaler is not None:
        try:
            # Detect pattern deviations
            deviations = detect_pattern_deviations(lstm_model, lstm_scaler, df['energy'], sequence_length=60)
            if len(deviations) > 0:
                for _, row in deviations.iterrows():
                    idx = int(row['index'])
                    if idx < len(df):
                        df.loc[idx, 'is_anomaly_lstm'] = row['is_anomaly']
                        df.loc[idx, 'lstm_predicted'] = row['predicted']
                        df.loc[idx, 'lstm_error'] = row['error']
        except Exception as e:
            st.warning(f"LSTM prediction error: {e}")
    
    # Combine both methods (anomaly if either detects it)
    df["is_anomaly"] = df["is_anomaly_iso"] | df["is_anomaly_lstm"]
    df["anomaly_flag"] = np.where(df["is_anomaly"], "Anomaly", "Normal")

    # Persist initial readings once per session
    if not initial_logged:
        log_readings(df, source="initial_batch", batch_id=batch_id)
        st.session_state["initial_logged"] = True

    # ---------------- Plot ----------------
    # Main energy consumption plot
    base = px.line(
        df, x="timestamp", y="energy",
        title="Energy Consumption Over Time - Anomaly Detection"
    )
    base.update_traces(line=dict(color="royalblue"), name="Actual Energy")
    
    # Add LSTM predictions if available
    if lstm_model is not None and lstm_scaler is not None:
        lstm_preds = df[df["lstm_predicted"].notna()]
        if len(lstm_preds) > 0:
            base.add_trace(go.Scatter(
                x=lstm_preds["timestamp"],
                y=lstm_preds["lstm_predicted"],
                mode="lines",
                line=dict(color="green", dash="dash", width=2),
                name="LSTM Predicted"
            ))
    
    # Overlay anomaly markers
    anom_iso = df[df["is_anomaly_iso"] & ~df["is_anomaly_lstm"]]
    anom_lstm = df[df["is_anomaly_lstm"] & ~df["is_anomaly_iso"]]
    anom_both = df[df["is_anomaly_iso"] & df["is_anomaly_lstm"]]
    
    if len(anom_iso) > 0:
        base.add_trace(go.Scatter(
            x=anom_iso["timestamp"], y=anom_iso["energy"],
            mode="markers",
            marker=dict(size=10, color="orange", symbol="circle"),
            name="Anomaly (Isolation Forest)"
        ))
    
    if len(anom_lstm) > 0:
        base.add_trace(go.Scatter(
            x=anom_lstm["timestamp"], y=anom_lstm["energy"],
            mode="markers",
            marker=dict(size=10, color="purple", symbol="square"),
            name="Anomaly (LSTM Pattern)"
        ))
    
    if len(anom_both) > 0:
        base.add_trace(go.Scatter(
            x=anom_both["timestamp"], y=anom_both["energy"],
            mode="markers",
            marker=dict(size=12, color="red", symbol="x"),
            name="Anomaly (Both Methods)"
        ))

    st.plotly_chart(base, width='stretch')

    # ---------------- Key metrics ----------------
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Average Power (W)", f"{df['energy'].mean():.2f}")
    col2.metric("Total Anomalies", int(df["is_anomaly"].sum()))
    col3.metric("Isolation Forest", int(df["is_anomaly_iso"].sum()))
    col4.metric("LSTM Pattern", int(df["is_anomaly_lstm"].sum()) if lstm_model else "N/A")
    
    # ---------------- LSTM Pattern Learning Insights ----------------
    if lstm_model is not None and lstm_scaler is not None:
        st.markdown("---")
        st.subheader("🧠 LSTM Behavior Learning Insights")
        
        lstm_data = df[df["lstm_predicted"].notna()]
        if len(lstm_data) > 0:
            col1, col2 = st.columns(2)
            
            with col1:
                st.metric("LSTM Predictions", len(lstm_data))
                if len(lstm_data) > 0:
                    avg_error = lstm_data["lstm_error"].mean()
                    st.metric("Avg Prediction Error", f"{avg_error:.2f} W")
            
            with col2:
                pattern_deviations = lstm_data[lstm_data["is_anomaly_lstm"]]
                st.metric("Pattern Deviations", len(pattern_deviations))
                if len(pattern_deviations) > 0:
                    max_error = pattern_deviations["lstm_error"].max()
                    st.metric("Max Deviation", f"{max_error:.2f} W")
            
            # Pattern deviation plot
            if len(lstm_data) > 0:
                fig_pattern = go.Figure()
                fig_pattern.add_trace(go.Scatter(
                    x=lstm_data["timestamp"],
                    y=lstm_data["energy"],
                    mode="lines",
                    name="Actual",
                    line=dict(color="blue")
                ))
                fig_pattern.add_trace(go.Scatter(
                    x=lstm_data["timestamp"],
                    y=lstm_data["lstm_predicted"],
                    mode="lines",
                    name="LSTM Predicted",
                    line=dict(color="green", dash="dash")
                ))
                fig_pattern.add_trace(go.Scatter(
                    x=pattern_deviations["timestamp"],
                    y=pattern_deviations["energy"],
                    mode="markers",
                    name="Pattern Deviation",
                    marker=dict(size=10, color="red", symbol="x")
                ))
                fig_pattern.update_layout(
                    title="LSTM Pattern Learning: Actual vs Predicted",
                    xaxis_title="Time",
                    yaxis_title="Energy (W)",
                    height=400
                )
                st.plotly_chart(fig_pattern, width='stretch')
        else:
            st.info("LSTM model loaded but no predictions yet. More data needed for pattern detection.")

    # ---------------- Alerts ----------------
    with st.expander("Email alerts"):
        default_recipient = user_email or ""
        recipient = st.text_input("Recipient email", value=default_recipient, key="alert_recipient")
        if st.button("Send anomaly summary now"):
            send_anomaly_report(df, recipient)

    # ---------------- Table ----------------
    st.subheader("📋 Latest Readings")
    st.dataframe(
        df[["timestamp", "energy", "is_anomaly", "anomaly_flag"]]
          .tail(10)
          .reset_index(drop=True)
    )

    with st.expander("Stored history (latest 50)"):
        st.dataframe(fetch_recent_readings(50))

    with st.expander("Email log (latest 50)"):
        st.dataframe(fetch_email_logs(50))

    # ---------------- Live simulation ticker ----------------
    st.subheader("🕒 Live Monitoring (simulated)")
    placeholder = st.empty()
    
    # Maintain a rolling window for LSTM predictions
    if "live_energy_window" not in st.session_state:
        st.session_state.live_energy_window = []

    for _ in range(10):
        new_value = float(np.random.normal(220, 25))
        current_time = datetime.now().strftime("%H:%M:%S")
        ts_dt = datetime.now()

        # Isolation Forest prediction
        is_anom_iso = False
        if iso_model is not None:
            try:
                live_pred_iso = iso_model.predict(pd.DataFrame({"energy": [new_value]}))[0]
                is_anom_iso = live_pred_iso == -1
            except Exception:
                pass
        
        # LSTM prediction if model available
        is_anom_lstm = False
        lstm_pred_text = ""
        if lstm_model is not None and lstm_scaler is not None:
            st.session_state.live_energy_window.append(new_value)
            # Keep only last 60 values for LSTM
            if len(st.session_state.live_energy_window) > 60:
                st.session_state.live_energy_window = st.session_state.live_energy_window[-60:]
            
            if len(st.session_state.live_energy_window) >= 60:
                try:
                    window_array = np.array(st.session_state.live_energy_window).reshape(-1, 1)
                    scaled_window = lstm_scaler.transform(window_array).flatten()
                    pred, error, is_anom_lstm = predict_with_lstm(
                        lstm_model, lstm_scaler, scaled_window, sequence_length=60
                    )
                    if pred is not None:
                        lstm_pred_text = f" | LSTM: {pred:.1f}W (err: {error:.1f}W)"
                except Exception:
                    pass
        
        # Combined anomaly detection
        is_anom = is_anom_iso or is_anom_lstm
        log_single_reading(ts_dt, new_value, is_anom, source="live_sim", batch_id=batch_id)

        # Status display
        if is_anom_iso and is_anom_lstm:
            status = "⚠️ Anomaly (Both Methods)!"
            color = "red"
        elif is_anom_iso:
            status = "⚠️ Anomaly (Isolation Forest)!"
            color = "orange"
        elif is_anom_lstm:
            status = "⚠️ Pattern Deviation (LSTM)!"
            color = "purple"
        else:
            status = "Normal"
            color = "green"

        placeholder.markdown(
            f"**Time:** {current_time} | **Reading:** {new_value:.2f} W{lstm_pred_text} | "
            f"**Status:** <span style='color:{color}'>{status}</span>",
            unsafe_allow_html=True,
        )
        time.sleep(2)


# ---------------- Auth layer ----------------
st.set_page_config(page_title="Smart Home Energy Monitor", layout="wide")
ensure_schema()

# Initialize session state
if "user" not in st.session_state:
    st.session_state.user = None
if "auth_mode" not in st.session_state:
    st.session_state.auth_mode = "signin"  # "signin" or "signup"

# Check for email verification token in URL
query_params = st.query_params
if "verify_token" in query_params:
    token = query_params["verify_token"]
    success, message = verify_email_token(token)
    if success:
        st.success(message)
        st.session_state.auth_mode = "signin"
    else:
        st.error(message)
    # Clear the token from URL
    st.query_params.clear()

st.sidebar.title("🔒 Access")

# Check if user is logged in
if st.session_state.user:
    user = st.session_state.user
    st.sidebar.success(f"Welcome, {user['name']}!")
    st.sidebar.write(f"Email: {user['email']}")
    
    if st.sidebar.button("Logout", width='stretch'):
        st.session_state.user = None
        st.rerun()
    
    run_dashboard(user_email=user['email'])
else:
    # Auth mode selector
    auth_mode = st.sidebar.radio(
        "Choose an option",
        ["Sign In", "Sign Up"],
        key="auth_mode_radio"
    )
    st.session_state.auth_mode = "signin" if auth_mode == "Sign In" else "signup"
    
    if st.session_state.auth_mode == "signin":
        # Sign In Form
        with st.sidebar.form("signin_form"):
            st.subheader("Sign In")
            email = st.text_input("Email", key="signin_email")
            password = st.text_input("Password", type="password", key="signin_password")
            submit = st.form_submit_button("Sign In", width='stretch')
            
            if submit:
                if email and password:
                    success, user_info, message = signin_user(email, password)
                    if success:
                        st.session_state.user = user_info
                        st.rerun()
                    else:
                        st.error(message)
                else:
                    st.warning("Please fill in all fields.")
    
    else:
        # Sign Up Form
        with st.sidebar.form("signup_form"):
            st.subheader("Sign Up")
            name = st.text_input("Full Name", key="signup_name")
            email = st.text_input("Email", key="signup_email")
            password = st.text_input("Password", type="password", key="signup_password")
            confirm_password = st.text_input("Confirm Password", type="password", key="signup_confirm")
            submit = st.form_submit_button("Sign Up", width='stretch')
            
            if submit:
                if not all([name, email, password, confirm_password]):
                    st.warning("Please fill in all fields.")
                elif password != confirm_password:
                    st.error("Passwords do not match.")
                elif len(password) < 6:
                    st.error("Password must be at least 6 characters.")
                else:
                    success, message = signup_user(email, name, password)
                    if success:
                        st.success(message)
                    else:
                        st.error(message)
    
    st.info("Please sign in or sign up to access the dashboard.")
