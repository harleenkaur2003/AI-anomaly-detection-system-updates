# db.py

"""
Database operations for Energy Anomaly Detection System
Handles all SQLite database interactions
"""

import sqlite3
from datetime import datetime
import pandas as pd
import streamlit as st

DB_PATH = "energy.db"


@st.cache_resource
def get_db():
    """Create a cached SQLite connection and ensure tables exist."""
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA busy_timeout=3000;")
    init_db(conn)
    return conn


def ensure_schema() -> None:
    """Ensure DB schema exists even if connection was cached before migrations."""
    conn = get_db()
    init_db(conn)


def init_db(conn: sqlite3.Connection) -> None:
    """Initialize database schema with all required tables."""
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
    """Log a single energy reading to the database."""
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
    """Log email sending events to the database."""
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
    """Fetch recent energy readings from the database."""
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
    """Fetch recent email logs from the database."""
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


def fetch_historical_data(limit: int = 1000) -> pd.DataFrame:
    """Fetch historical energy readings for LSTM training."""
    conn = get_db()
    rows = conn.execute(
        """
        SELECT timestamp, energy, created_at
        FROM readings
        ORDER BY created_at ASC, id ASC
        LIMIT ?
        """,
        (limit,),
    ).fetchall()
    if not rows:
        return pd.DataFrame(columns=["timestamp", "energy", "created_at"])
    df = pd.DataFrame(rows)
    # Convert timestamp to datetime if it's a string
    if 'timestamp' in df.columns:
        df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
    return df.sort_values('timestamp').reset_index(drop=True)

