"""Authentication & student account management for StudyMate AI."""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
from typing import Any

import streamlit as st

import database as db
from utils import render_badge

EMAIL_REGEX = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def hash_password(password: str, salt: str | None = None) -> tuple[str, str]:
    """Return (hex_hash, hex_salt) using PBKDF2-HMAC-SHA256."""
    use_salt = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        bytes.fromhex(use_salt),
        120_000,
    ).hex()
    return digest, use_salt


def verify_password(password: str, stored_hash: str, salt: str) -> bool:
    """Verify a plaintext password against its stored PBKDF2 hash."""
    candidate_hash, _ = hash_password(password, salt=salt)
    return hmac.compare_digest(candidate_hash, stored_hash)


def sanitize_user(user_row: dict[str, Any]) -> dict[str, Any]:
    """Strip sensitive auth fields before storing user info in session_state."""
    return {
        "id": user_row["id"],
        "name": user_row["name"],
        "email": user_row["email"],
        "daily_study_goal_hrs": float(user_row.get("daily_study_goal_hrs", 4.0)),
        "fcm_token": user_row.get("fcm_token", ""),
        "created_at": user_row.get("created_at", ""),
    }


def register_student(
    name: str,
    email: str,
    password: str,
    daily_goal_hrs: float = 4.0,
) -> tuple[bool, str, dict[str, Any] | None]:
    """Validate and register a new private student account."""
    clean_name = name.strip()
    clean_email = email.strip().lower()

    if len(clean_name) < 2:
        return False, "Please enter your full name (at least 2 characters).", None
    if not EMAIL_REGEX.match(clean_email):
        return False, "Please enter a valid email address.", None
    if len(password) < 6:
        return False, "Password must be at least 6 characters long.", None
    if db.get_user_by_email(clean_email):
        return False, "An account with this email already exists. Please log in.", None

    pw_hash, salt = hash_password(password)
    user_id = db.create_user(
        name=clean_name,
        email=clean_email,
        password_hash=pw_hash,
        salt=salt,
        daily_study_goal_hrs=daily_goal_hrs,
    )
    user = db.get_user_by_id(user_id)
    return True, "Account created successfully!", sanitize_user(user) if user else None


def authenticate_student(email: str, password: str) -> tuple[bool, str, dict[str, Any] | None]:
    """Authenticate an existing student by email and password."""
    clean_email = email.strip().lower()
    if not clean_email or not password:
        return False, "Email and password are required.", None

    user_row = db.get_user_by_email(clean_email)
    if not user_row:
        return False, "No account found with that email.", None
    if not verify_password(password, user_row["password_hash"], user_row["salt"]):
        return False, "Incorrect password. Please try again.", None

    return True, f"Welcome back, {user_row['name']}!", sanitize_user(user_row)


def logout() -> None:
    """Clear active student session."""
    for key in list(st.session_state.keys()):
        if key not in ("theme_mode",):
            del st.session_state[key]


def render_auth_page() -> None:
    """Render the modern StudyMate AI Login & Signup experience."""
    col_pad_l, col_main, col_pad_r = st.columns([1, 2.1, 1])
    with col_main:
        st.markdown(
            f"""
            <div class="sm-card" style="text-align:center; padding: 1.8rem 1.4rem;">
                <div style="font-size:2.4rem; margin-bottom:0.35rem;">🎓</div>
                <h1 style="margin:0; font-size:2rem; font-weight:800;">StudyMate AI</h1>
                <p style="color:var(--sm-muted); margin-top:0.35rem; margin-bottom:0.8rem;">
                    Personalized Study Tracker, ML Exam Score Predictor & Voice-Enabled Claude Tutor
                </p>
                {render_badge("100% Custom Subjects", "#6366F1")}
                {render_badge("ML Exam Readiness", "#10B981")}
                {render_badge("Claude AI + Voice", "#EC4899")}
            </div>
            """,
            unsafe_allow_html=True,
        )

        tab_login, tab_signup = st.tabs(["🔐 Login", "✨ Create Student Account"])

        with tab_login:
            with st.form("login_form", clear_on_submit=False):
                email = st.text_input("Email Address", placeholder="student@university.edu")
                password = st.text_input("Password", type="password", placeholder="Enter your password")
                submitted = st.form_submit_button("Sign In", use_container_width=True, type="primary")
                if submitted:
                    ok, msg, user = authenticate_student(email, password)
                    if ok and user:
                        st.session_state["user"] = user
                        st.success(msg)
                        st.rerun()
                    else:
                        st.error(msg)

        with tab_signup:
            with st.form("signup_form", clear_on_submit=False):
                name = st.text_input("Full Name", placeholder="e.g., Ayesha Khan")
                email_s = st.text_input("Email Address", placeholder="ayesha@university.edu")
                pw1 = st.text_input("Password (min 6 chars)", type="password")
                pw2 = st.text_input("Confirm Password", type="password")
                goal_hrs = st.slider("Daily Study Goal (hours)", 1.0, 12.0, 4.0, 0.5)
                submitted_s = st.form_submit_button("Create Private Account", use_container_width=True, type="primary")
                if submitted_s:
                    if pw1 != pw2:
                        st.error("Passwords do not match.")
                    else:
                        ok, msg, user = register_student(name, email_s, pw1, goal_hrs)
                        if ok and user:
                            st.session_state["user"] = user
                            st.success(msg)
                            st.rerun()
                        else:
                            st.error(msg)

        st.caption(
            "Every student account is private and starts completely blank. "
            "After signing in, add your own subjects or use the optional 'Load Demo Data' button in the sidebar."
        )
