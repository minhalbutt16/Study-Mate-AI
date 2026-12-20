"""Shared utilities, theme styling, badges, and date/streak helpers for StudyMate AI."""

from __future__ import annotations

import socket
from datetime import date, datetime, timedelta
from typing import Iterable

import streamlit as st

DIFFICULTY_LEVELS = ["Easy", "Medium", "Hard"]
TOPIC_STATUSES = ["Not Started", "Learning", "Practicing", "Revised", "Mastered"]
RECORD_TYPES = ["Quiz", "Assignment", "Previous Exam"]
PLAN_ACTIVITIES = [
    "Revise",
    "Practice Questions",
    "Watch Lecture",
    "Solve Past Paper",
    "Take Quiz",
]
REMINDER_TYPES = [
    "Daily Study",
    "Subject Revision",
    "Quiz Prep",
    "Exam Countdown",
    "Incomplete Topic",
    "Study Streak",
]
SUBJECT_COLORS = [
    "#6366F1",  # Indigo
    "#10B981",  # Emerald
    "#EC4899",  # Pink
    "#F59E0B",  # Amber
    "#06B6D4",  # Cyan
    "#8B5CF6",  # Violet
    "#EF4444",  # Rose
    "#3B82F6",  # Blue
]


def get_risk_level(predicted_score: float) -> tuple[str, str, str]:
    """Classify predicted exam score into (label, hex_color, emoji)."""
    if predicted_score >= 75.0:
        return ("Safe", "#10B981", "🟢")
    if predicted_score >= 60.0:
        return ("Needs Improvement", "#F59E0B", "🟡")
    return ("High Risk", "#EF4444", "🔴")


def format_duration(seconds: int | float) -> str:
    """Format seconds as HH:MM:SS."""
    secs = max(0, int(round(seconds)))
    hrs, rem = divmod(secs, 3600)
    mins, s = divmod(rem, 60)
    return f"{hrs:02d}:{mins:02d}:{s:02d}"


def format_hours_short(seconds: int | float) -> str:
    """Format seconds into readable hours/minutes like '2.5 hrs' or '45 min'."""
    secs = max(0, int(round(seconds)))
    if secs < 3600:
        return f"{secs // 60} min"
    return f"{secs / 3600.0:.1f} hrs"


def days_until(date_str: str | None) -> int | None:
    """Return integer days remaining until a YYYY-MM-DD date string."""
    if not date_str:
        return None
    try:
        target = datetime.strptime(date_str[:10], "%Y-%m-%d").date()
        return (target - date.today()).days
    except ValueError:
        return None


def calculate_streak(study_dates: Iterable[str]) -> tuple[int, int]:
    """Return (current_streak_days, best_streak_days) from YYYY-MM-DD strings."""
    parsed: set[date] = set()
    for d in study_dates:
        if not d:
            continue
        try:
            parsed.add(datetime.strptime(d[:10], "%Y-%m-%d").date())
        except ValueError:
            continue
    if not parsed:
        return (0, 0)

    today = date.today()
    anchor = today if today in parsed else (today - timedelta(days=1) if (today - timedelta(days=1)) in parsed else None)
    current_streak = 0
    if anchor is not None:
        cursor = anchor
        while cursor in parsed:
            current_streak += 1
            cursor -= timedelta(days=1)

    sorted_days = sorted(parsed)
    best_streak = 1
    run = 1
    for i in range(1, len(sorted_days)):
        if (sorted_days[i] - sorted_days[i - 1]).days == 1:
            run += 1
            best_streak = max(best_streak, run)
        else:
            run = 1
    return (current_streak, best_streak)


def plotly_theme(theme_mode: str) -> dict[str, str]:
    """Return Plotly layout styling matching Dark or Light mode."""
    is_dark = theme_mode.lower() == "dark"
    return {
        "template": "plotly_dark" if is_dark else "plotly_white",
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "font_color": "#F8FAFC" if is_dark else "#0F172A",
        "grid_color": "rgba(148,163,184,0.16)" if is_dark else "rgba(15,23,42,0.1)",
    }


def inject_theme_css(theme_mode: str = "Dark") -> None:
    """Inject modern, responsive Dark/Light UI styles into the Streamlit app."""
    is_dark = theme_mode.lower() == "dark"
    bg = "#0B1120" if is_dark else "#F8FAFC"
    surface = "rgba(30, 41, 59, 0.72)" if is_dark else "rgba(255, 255, 255, 0.92)"
    sidebar_bg = "#0F172A" if is_dark else "#FFFFFF"
    text = "#F8FAFC" if is_dark else "#0F172A"
    muted = "#94A3B8" if is_dark else "#475569"
    border = "rgba(148, 163, 184, 0.18)" if is_dark else "rgba(15, 23, 42, 0.10)"
    accent = "#6366F1"

    st.markdown(
        f"""
        <style>
        :root {{
            --sm-bg: {bg};
            --sm-surface: {surface};
            --sm-text: {text};
            --sm-muted: {muted};
            --sm-border: {border};
            --sm-accent: {accent};
        }}
        .stApp {{
            background-color: var(--sm-bg);
            color: var(--sm-text);
        }}
        section[data-testid="stSidebar"] {{
            background-color: {sidebar_bg};
            border-right: 1px solid var(--sm-border);
        }}
        .stMarkdown, .stText, p, h1, h2, h3, h4, label {{
            color: var(--sm-text);
        }}
        .sm-card {{
            background: var(--sm-surface);
            border: 1px solid var(--sm-border);
            border-radius: 16px;
            padding: 1.1rem 1.25rem;
            margin-bottom: 0.85rem;
            backdrop-filter: blur(10px);
            box-shadow: 0 4px 20px rgba(0, 0, 0, 0.08);
        }}
        .sm-kpi-label {{
            font-size: 0.82rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: var(--sm-muted);
            margin-bottom: 0.25rem;
        }}
        .sm-kpi-value {{
            font-size: 1.75rem;
            font-weight: 800;
            line-height: 1.15;
            margin-bottom: 0.15rem;
        }}
        .sm-kpi-sub {{
            font-size: 0.82rem;
            color: var(--sm-muted);
        }}
        .sm-badge {{
            display: inline-block;
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.02em;
        }}
        .sm-empty {{
            border: 1.5px dashed var(--sm-border);
            border-radius: 18px;
            padding: 2.2rem 1.4rem;
            text-align: center;
            background: var(--sm-surface);
            margin: 1rem 0;
        }}
        .sm-timer-display {{
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            font-size: clamp(2.4rem, 7vw, 4.5rem);
            font-weight: 800;
            letter-spacing: 0.05em;
            text-align: center;
            padding: 1.25rem 0.5rem;
            border-radius: 18px;
            border: 1px solid var(--sm-border);
            background: linear-gradient(135deg, rgba(99,102,241,0.16), rgba(16,185,129,0.10));
            margin: 0.75rem 0 1rem 0;
        }}
        @media (max-width: 768px) {{
            .block-container {{
                padding-left: 0.9rem !important;
                padding-right: 0.9rem !important;
                padding-top: 2.5rem !important;
            }}
            .sm-card {{
                padding: 0.9rem 1rem;
            }}
            .sm-kpi-value {{
                font-size: 1.4rem;
            }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, subtitle: str = "", accent_color: str = "#6366F1") -> None:
    """Render a clean KPI metric card."""
    st.markdown(
        f"""
        <div class="sm-card" style="border-top: 3px solid {accent_color};">
            <div class="sm-kpi-label">{label}</div>
            <div class="sm-kpi-value">{value}</div>
            <div class="sm-kpi-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_badge(text: str, color: str = "#6366F1") -> str:
    """Return HTML pill badge snippet."""
    return (
        f'<span class="sm-badge" style="background:{color}22; color:{color}; '
        f'border:1px solid {color}55;">{text}</span>'
    )


def render_empty_state(title: str, subtitle: str, icon: str = "📚") -> None:
    """Render a friendly empty state panel when no records exist."""
    st.markdown(
        f"""
        <div class="sm-empty">
            <div style="font-size:2.4rem; margin-bottom:0.5rem;">{icon}</div>
            <div style="font-size:1.15rem; font-weight:700; margin-bottom:0.35rem;">{title}</div>
            <div style="font-size:0.92rem; color:var(--sm-muted); max-width:520px; margin:0 auto;">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def get_local_ip() -> str:
    """Return the machine's active LAN/Wi-Fi IPv4 address if available."""
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.connect(("8.8.8.8", 80))
        ip = sock.getsockname()[0]
        sock.close()
        return ip
    except OSError:
        try:
            return socket.gethostbyname(socket.gethostname())
        except OSError:
            return "127.0.0.1"
