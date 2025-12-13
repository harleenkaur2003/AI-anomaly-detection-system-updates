# auth.py

"""
Authentication module for Energy Anomaly Detection System
Handles user signup, signin, and password management
"""

import secrets
import bcrypt
import sqlite3
from datetime import datetime
import streamlit as st
from db import get_db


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
    from smtp import send_email
    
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
    from smtp import send_email
    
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

