# app.py
# Streamlit dashboard for Smart Home Energy Anomaly Detection
# after fixes: clearer columns, red anomaly markers overlay, clean metrics/table, live ticker

import os
import smtplib
import sqlite3
from email.mime.text import MIMEText
from datetime import datetime
import time

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv
from sklearn.ensemble import IsolationForest

# Load environment variables from .env if present
load_dotenv()

DB_PATH = "energy.db"


@st.cache_resource
def get_db():
    """Create a cached SQLite connection and ensure tables exist."""
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA busy_timeout=3000;")
    return conn


def ensure_schema() -> None:
    """Ensure DB schema exists even if connection was cached before migrations."""
    conn = get_db()
    init_db(conn)


def init_db(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS readings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            energy REAL NOT NULL,
            is_anomaly INTEGER NOT NULL,
            source TEXT NOT NULL,
            batch_id TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS email_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            logged_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            recipient TEXT,
            subject TEXT,
            success INTEGER NOT NULL,
            error TEXT
        );
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            email TEXT UNIQUE NOT NULL,
            name TEXT NOT NULL,
            password_hash TEXT NOT NULL,
            is_verified INTEGER DEFAULT 0,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            last_login TIMESTAMP
        );
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS verification_tokens (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            email TEXT NOT NULL,
            token TEXT NOT NULL,
            expires_at TIMESTAMP NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (email) REFERENCES users(email)
        );
        """
    )
    conn.commit()


def log_readings(df: pd.DataFrame, source: str, batch_id: str | None = None) -> None:
    """Persist a dataframe of readings into SQLite."""
    conn = get_db()
    try:
        payload = [
            (
                row["timestamp"].isoformat() if isinstance(row["timestamp"], (datetime, pd.Timestamp)) else str(row["timestamp"]),
                float(row["energy"]),
                1 if bool(row["is_anomaly"]) else 0,
                source,
                batch_id,
            )
            for _, row in df.iterrows()
        ]
        cursor = conn.cursor()
        cursor.executemany(
            "INSERT INTO readings (timestamp, energy, is_anomaly, source, batch_id) VALUES (?, ?, ?, ?, ?)",
            payload,
        )
        conn.commit()
        cursor.close()
    except sqlite3.Error as e:
        st.error(f"Database error: {e}")
        conn.rollback()


def log_single_reading(timestamp: datetime, energy: float, is_anomaly: bool, source: str, batch_id: str | None = None) -> None:
    conn = get_db()
    try:
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO readings (timestamp, energy, is_anomaly, source, batch_id) VALUES (?, ?, ?, ?, ?)",
            (timestamp.isoformat(), float(energy), 1 if is_anomaly else 0, source, batch_id),
        )
        conn.commit()
        cursor.close()
    except sqlite3.Error as e:
        st.error(f"Database error: {e}")
        conn.rollback()


def log_email_event(recipient: str | None, subject: str, success: bool, error: str | None = None) -> None:
    conn = get_db()
    try:
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO email_logs (recipient, subject, success, error) VALUES (?, ?, ?, ?)",
            (recipient, subject, 1 if success else 0, error),
        )
        conn.commit()
        cursor.close()
    except sqlite3.Error as e:
        st.error(f"Database error: {e}")
        conn.rollback()


def fetch_recent_readings(limit: int = 50) -> pd.DataFrame:
    conn = get_db()
    rows = conn.execute(
        """
        SELECT timestamp, energy, is_anomaly, source, batch_id, created_at
        FROM readings
        ORDER BY id DESC
        LIMIT ?
        """,
        (limit,),
    ).fetchall()
    if not rows:
        return pd.DataFrame(columns=["timestamp", "energy", "is_anomaly", "source", "batch_id", "created_at"])
    return pd.DataFrame(rows)


def fetch_email_logs(limit: int = 50) -> pd.DataFrame:
    conn = get_db()
    rows = conn.execute(
        """
        SELECT logged_at, recipient, subject, success, error
        FROM email_logs
        ORDER BY id DESC
        LIMIT ?
        """,
        (limit,),
    ).fetchall()
    if not rows:
        return pd.DataFrame(columns=["logged_at", "recipient", "subject", "success", "error"])
    return pd.DataFrame(rows)

# ---------------- Helpers ----------------
def send_email(subject: str, body: str, to_email: str) -> bool:
    """Send an email using SMTP settings from Streamlit secrets or env vars.
    
    For Gmail: You need to use an App Password (not your regular password).
    Enable 2FA and generate an app password at: https://myaccount.google.com/apppasswords
    Use that app password in SMTP_PASS environment variable.
    
    Note: Restart Streamlit after updating .env file for changes to take effect.
    """
    # Reload .env to get latest values
    load_dotenv(override=True)
    
    try:
        smtp_cfg = st.secrets.get("smtp", {}) if hasattr(st, "secrets") else {}
    except Exception:
        smtp_cfg = {}
    host = smtp_cfg.get("host") or os.getenv("SMTP_HOST")
    port = int(smtp_cfg.get("port") or os.getenv("SMTP_PORT", "587"))
    user = smtp_cfg.get("user") or os.getenv("SMTP_USER")
    password = smtp_cfg.get("password") or os.getenv("SMTP_PASS")
    use_tls = smtp_cfg.get("use_tls", True if os.getenv("SMTP_USE_TLS", "true").lower() == "true" else False)
    from_email = smtp_cfg.get("from_email") or os.getenv("SMTP_FROM", user or "")
    
    # Debug: Show config status (hide password)
    if not password:
        st.warning("⚠️ SMTP_PASS not found. Check your .env file and restart Streamlit.")

    if not all([host, port, from_email, to_email]):
        st.warning("SMTP settings incomplete. Set smtp.* in secrets or SMTP_* env vars.")
        return False

    msg = MIMEText(body)
    msg["Subject"] = subject
    msg["From"] = from_email
    msg["To"] = to_email

    try:
        with smtplib.SMTP(host, port, timeout=10) as server:
            if use_tls:
                server.starttls()
            if user and password:
                server.login(user, password)
            server.sendmail(from_email, [to_email], msg.as_string())
        log_email_event(to_email, subject, success=True)
        return True
    except Exception as exc:  # pragma: no cover - display failure to user
        log_email_event(to_email, subject, success=False, error=str(exc))
        st.error(f"Failed to send email: {exc}")
        return False

def generate_data(n_points=96, seed=42):
    # Remove the fixed seed
    # np.random.seed(seed)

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


def send_anomaly_report(df: pd.DataFrame, recipient: str) -> None:
    """Email a small anomaly summary to the given recipient."""
    anomaly_count = int(df["is_anomaly"].sum())
    if anomaly_count == 0:
        st.info("No anomalies to report right now.")
        return

    latest_anoms = df[df["is_anomaly"]].tail(5)
    body = (
        f"Smart Home Energy Monitor detected {anomaly_count} anomalies today.\n\n"
        f"Latest anomalies:\n"
    )
    for _, row in latest_anoms.iterrows():
        body += f"- {row['timestamp']:%H:%M} | {row['energy']:.1f} W\n"

    subject = "Energy Monitor: Anomaly Alert"
    if send_email(subject, body, recipient):
        st.success(f"Sent anomaly report to {recipient}")


# ---------------- Email-based Authentication ----------------
import secrets
import bcrypt

def hash_password(password: str) -> str:
    """Hash password using bcrypt."""
    salt = bcrypt.gensalt()
    return bcrypt.hashpw(password.encode('utf-8'), salt).decode('utf-8')

def verify_password(password: str, password_hash: str) -> bool:
    """Verify password against hash."""
    try:
        return bcrypt.checkpw(password.encode('utf-8'), password_hash.encode('utf-8'))
    except Exception:
        return False

def generate_verification_token() -> str:
    """Generate a secure verification token."""
    return secrets.token_urlsafe(32)

def signup_user(email: str, name: str, password: str) -> tuple[bool, str]:
    """Register a new user and send verification email."""
    conn = get_db()
    try:
        cursor = conn.cursor()
        # Check if email already exists
        existing = cursor.execute("SELECT id FROM users WHERE email = ?", (email.lower(),)).fetchone()
        if existing:
            return False, "Email already registered. Please sign in instead."
        
        # Hash password
        password_hash = hash_password(password)
        
        # Insert user - mark as verified by default (email verification is optional)
        cursor.execute(
            "INSERT INTO users (email, name, password_hash, is_verified) VALUES (?, ?, ?, ?)",
            (email.lower(), name, password_hash, 1)
        )
        
        # Generate verification token
        token = generate_verification_token()
        expires_at = datetime.now().timestamp() + 86400  # 24 hours
        
        cursor.execute(
            "INSERT INTO verification_tokens (email, token, expires_at) VALUES (?, ?, ?)",
            (email.lower(), token, expires_at)
        )
        
        conn.commit()
        cursor.close()
        
        # Email verification is optional - account is already verified
        # Optionally send welcome email if SMTP is configured
        try:
            verification_url = f"http://localhost:8501/?verify_token={token}"
            body = f"""
Hello {name},

Thank you for signing up for Smart Home Energy Monitor!

Your account is ready to use. You can sign in anytime.

Best regards,
Energy Monitor Team
            """
            send_email("Welcome to Energy Monitor", body.strip(), email)
        except Exception:
            pass  # Email sending is optional
        
        return True, "Signup successful! You can now sign in."
    except sqlite3.Error as e:
        conn.rollback()
        return False, f"Database error: {e}"
    except Exception as e:
        return False, f"Error: {e}"

def verify_email_token(token: str) -> tuple[bool, str]:
    """Verify email token and activate user account."""
    conn = get_db()
    try:
        cursor = conn.cursor()
        row = cursor.execute(
            "SELECT email, expires_at FROM verification_tokens WHERE token = ?",
            (token,)
        ).fetchone()
        
        if not row:
            return False, "Invalid verification token."
        
        email, expires_at = row["email"], row["expires_at"]
        
        if datetime.now().timestamp() > expires_at:
            return False, "Verification token has expired. Please sign up again."
        
        # Mark user as verified
        cursor.execute("UPDATE users SET is_verified = 1 WHERE email = ?", (email,))
        cursor.execute("DELETE FROM verification_tokens WHERE token = ?", (token,))
        conn.commit()
        cursor.close()
        
        return True, "Email verified successfully! You can now sign in."
    except sqlite3.Error as e:
        conn.rollback()
        return False, f"Database error: {e}"

def manually_verify_email(email: str) -> tuple[bool, str]:
    """Manually verify an email address (for development/testing when SMTP fails)."""
    conn = get_db()
    try:
        cursor = conn.cursor()
        email_lower = email.lower()
        row = cursor.execute(
            "SELECT is_verified FROM users WHERE email = ?",
            (email_lower,)
        ).fetchone()
        
        if not row:
            # Check if email exists with different case
            all_users = cursor.execute("SELECT email, is_verified FROM users").fetchall()
            return False, f"Email '{email_lower}' not found in database. Found {len(all_users)} user(s)."
        
        if row["is_verified"]:
            return True, "Email already verified. You can sign in."
        
        # Verify the user
        cursor.execute("UPDATE users SET is_verified = 1 WHERE email = ?", (email_lower,))
        cursor.execute("DELETE FROM verification_tokens WHERE email = ?", (email_lower,))
        
        # Verify the update worked
        updated_row = cursor.execute(
            "SELECT is_verified FROM users WHERE email = ?",
            (email_lower,)
        ).fetchone()
        
        if updated_row and updated_row["is_verified"]:
            conn.commit()
            cursor.close()
            return True, "Email manually verified. You can now sign in."
        else:
            conn.rollback()
            cursor.close()
            return False, "Failed to update verification status."
            
    except sqlite3.Error as e:
        conn.rollback()
        return False, f"Database error: {e}"
    except Exception as e:
        return False, f"Unexpected error: {e}"

def resend_verification_email(email: str) -> tuple[bool, str]:
    """Resend verification email to user."""
    conn = get_db()
    try:
        cursor = conn.cursor()
        # Check if user exists
        row = cursor.execute(
            "SELECT name, is_verified FROM users WHERE email = ?",
            (email.lower(),)
        ).fetchone()
        
        if not row:
            return False, "Email not found. Please sign up first."
        
        if row["is_verified"]:
            return False, "Email already verified. You can sign in."
        
        name = row["name"]
        
        # Delete old tokens for this email
        cursor.execute("DELETE FROM verification_tokens WHERE email = ?", (email.lower(),))
        
        # Generate new verification token
        token = generate_verification_token()
        expires_at = datetime.now().timestamp() + 86400  # 24 hours
        
        cursor.execute(
            "INSERT INTO verification_tokens (email, token, expires_at) VALUES (?, ?, ?)",
            (email.lower(), token, expires_at)
        )
        
        conn.commit()
        cursor.close()
        
        # Send verification email
        verification_url = f"http://localhost:8501/?verify_token={token}"
        body = f"""
Hello {name},

You requested a new verification email for Smart Home Energy Monitor.

Please verify your email by clicking the link below:
{verification_url}

This link will expire in 24 hours.

If you didn't request this, please ignore this email.

Best regards,
Energy Monitor Team
        """
        email_sent = send_email("Verify your email - Energy Monitor", body.strip(), email)
        
        if email_sent:
            return True, "Verification email sent! Please check your inbox."
        else:
            return False, "Failed to send verification email. Please check your SMTP settings or use 'Manual Verify' instead."
    except sqlite3.Error as e:
        conn.rollback()
        return False, f"Database error: {e}"
    except Exception as e:
        return False, f"Error: {e}"

def signin_user(email: str, password: str) -> tuple[bool, dict | None, str]:
    """Authenticate user and return user info if successful. Email verification is optional."""
    conn = get_db()
    try:
        cursor = conn.cursor()
        row = cursor.execute(
            "SELECT id, email, name, password_hash, is_verified FROM users WHERE email = ?",
            (email.lower(),)
        ).fetchone()
        
        if not row:
            return False, None, "Invalid email or password."
        
        if not verify_password(password, row["password_hash"]):
            return False, None, "Invalid email or password."
        
        # Email verification is optional - allow sign-in regardless
        # Auto-verify on first successful sign-in if not already verified
        if not row["is_verified"]:
            cursor.execute("UPDATE users SET is_verified = 1 WHERE email = ?", (email.lower(),))
        
        # Update last login
        cursor.execute(
            "UPDATE users SET last_login = ? WHERE email = ?",
            (datetime.now().isoformat(), email.lower())
        )
        conn.commit()
        cursor.close()
        
        user_info = {
            "id": row["id"],
            "email": row["email"],
            "name": row["name"]
        }
        
        return True, user_info, "Sign in successful!"
    except sqlite3.Error as e:
        return False, None, f"Database error: {e}"
    except Exception as e:
        return False, None, f"Error: {e}"


def run_dashboard(user_email: str | None = None) -> None:
    # ---------------- UI setup ----------------
    st.title("⚡ Smart Home Energy Anomaly Detection Dashboard")
    st.write("Real-time simulation of smart-meter readings with AI-based anomaly detection.")

    # ---------------- Data ----------------
    batch_id = st.session_state.setdefault("run_batch_id", datetime.now().isoformat())
    initial_logged = st.session_state.get("initial_logged", False)
    df = generate_data()

    # ---------------- Model (Edge/Cloud layer) ----------------
    model = IsolationForest(contamination=0.03, random_state=42)
    pred = model.fit_predict(df[["energy"]])  # -1 = anomaly, 1 = normal
    df["pred"] = pred
    df["is_anomaly"] = df["pred"] == -1
    df["anomaly_flag"] = np.where(df["is_anomaly"], "Anomaly", "Normal")

    # Persist initial readings once per session
    if not initial_logged:
        log_readings(df, source="initial_batch", batch_id=batch_id)
        st.session_state["initial_logged"] = True

    # ---------------- Plot ----------------
    base = px.line(
        df, x="timestamp", y="energy",
        title="Energy Consumption Over Time (Red = Anomaly)"
    )
    base.update_traces(line=dict(color="royalblue"), name="Energy")

    # overlay anomaly markers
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

    for _ in range(10):
        new_value = float(np.random.normal(220, 25))
        current_time = datetime.now().strftime("%H:%M:%S")
        ts_dt = datetime.now()

        # keep the same feature name used in training to avoid sklearn warnings
        live_pred = model.predict(pd.DataFrame({"energy": [new_value]}))[0]
        is_anom = live_pred == -1
        log_single_reading(ts_dt, new_value, is_anom, source="live_sim", batch_id=batch_id)

        status = "⚠️ Anomaly Detected!" if is_anom else "Normal"
        color = "red" if is_anom else "green"

        placeholder.markdown(
            f"**Time:** {current_time} | **Reading:** {new_value:.2f} W | "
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
    
    if st.sidebar.button("Logout", use_container_width=True):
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
            submit = st.form_submit_button("Sign In", use_container_width=True)
            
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
            submit = st.form_submit_button("Sign Up", use_container_width=True)
            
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