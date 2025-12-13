# smtp.py

"""
SMTP Email functionality for Energy Anomaly Detection System
Handles email sending and notifications
"""

import os
import smtplib
from email.mime.text import MIMEText
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from db import log_email_event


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
    except Exception as exc:
        log_email_event(to_email, subject, success=False, error=str(exc))
        st.error(f"Failed to send email: {exc}")
        return False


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

