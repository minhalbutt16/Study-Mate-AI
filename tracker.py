"""Live study timer, Pomodoro 25/5 mode, and study productivity analytics."""

from __future__ import annotations

import time
from datetime import date, datetime, timedelta
from typing import Any

import pandas as pd
import streamlit as st

import database as db
from subjects import get_subject_performance_summary
from utils import calculate_streak, format_duration, format_hours_short, render_empty_state, render_kpi_card

POMODORO_FOCUS_SECONDS = 25 * 60
POMODORO_BREAK_SECONDS = 5 * 60


def _bucket_time_of_day(hour: int) -> str:
    if 5 <= hour < 12:
        return "Morning (05:00–11:59)"
    if 12 <= hour < 17:
        return "Afternoon (12:00–16:59)"
    if 17 <= hour < 22:
        return "Evening (17:00–21:59)"
    return "Night (22:00–04:59)"


def compute_study_stats(user_id: int) -> dict[str, Any]:
    """Compute today/weekly/monthly hours, streaks, productive window, and subject/topic totals."""
    sessions = db.get_study_sessions(user_id)
    summary_df = get_subject_performance_summary(user_id)

    today_str = date.today().strftime("%Y-%m-%d")
    week_cutoff = (date.today() - timedelta(days=6)).strftime("%Y-%m-%d")
    month_cutoff = (date.today() - timedelta(days=29)).strftime("%Y-%m-%d")

    if not sessions:
        best_sub = None
        weak_sub = None
        if not summary_df.empty:
            marked = summary_df[summary_df["has_marks"]]
            if not marked.empty:
                best_sub = marked.sort_values("overall_avg", ascending=False).iloc[0]["subject_name"]
                weak_sub = marked.sort_values("overall_avg", ascending=True).iloc[0]["subject_name"]
        return {
            "today_seconds": 0,
            "week_seconds": 0,
            "month_seconds": 0,
            "total_seconds": 0,
            "current_streak": 0,
            "best_streak": 0,
            "productive_time": "Not enough data",
            "best_subject": best_sub or "N/A",
            "weakest_subject": weak_sub or "N/A",
            "subject_df": pd.DataFrame(),
            "topic_df": pd.DataFrame(),
        }

    df = pd.DataFrame(sessions)
    today_sec = int(df.loc[df["study_date"] == today_str, "focused_seconds"].sum())
    week_sec = int(df.loc[df["study_date"] >= week_cutoff, "focused_seconds"].sum())
    month_sec = int(df.loc[df["study_date"] >= month_cutoff, "focused_seconds"].sum())
    total_sec = int(df["focused_seconds"].sum())

    cur_streak, best_streak = calculate_streak(df["study_date"].tolist())

    # Most productive time of day
    hours_list: list[int] = []
    for ts in df["started_at"]:
        try:
            hours_list.append(datetime.strptime(str(ts)[:19], "%Y-%m-%d %H:%M:%S").hour)
        except ValueError:
            hours_list.append(12)
    df["hour_of_day"] = hours_list
    df["time_bucket"] = df["hour_of_day"].apply(_bucket_time_of_day)
    bucket_totals = df.groupby("time_bucket")["focused_seconds"].sum()
    productive_time = str(bucket_totals.idxmax()) if not bucket_totals.empty else "Not enough data"

    subject_df = (
        df.groupby("subject_name", as_index=False)["focused_seconds"]
        .sum()
        .assign(hours=lambda x: (x["focused_seconds"] / 3600.0).round(2))
        .sort_values("focused_seconds", ascending=False)
    )

    topic_df = (
        df.assign(topic_label=df["topic_name"].fillna("General Study"))
        .groupby(["subject_name", "topic_label"], as_index=False)["focused_seconds"]
        .sum()
        .assign(hours=lambda x: (x["focused_seconds"] / 3600.0).round(2))
        .sort_values("focused_seconds", ascending=False)
    )

    best_sub = "N/A"
    weak_sub = "N/A"
    if not summary_df.empty:
        marked = summary_df[summary_df["has_marks"]]
        if not marked.empty:
            best_sub = str(marked.sort_values(["overall_avg", "total_study_hours"], ascending=[False, False]).iloc[0]["subject_name"])
            weak_sub = str(marked.sort_values(["overall_avg", "total_study_hours"], ascending=[True, True]).iloc[0]["subject_name"])
        elif not subject_df.empty:
            best_sub = str(subject_df.iloc[0]["subject_name"])
            weak_sub = str(subject_df.iloc[-1]["subject_name"])

    return {
        "today_seconds": today_sec,
        "week_seconds": week_sec,
        "month_seconds": month_sec,
        "total_seconds": total_sec,
        "current_streak": cur_streak,
        "best_streak": best_streak,
        "productive_time": productive_time,
        "best_subject": best_sub,
        "weakest_subject": weak_sub,
        "subject_df": subject_df,
        "topic_df": topic_df,
    }


def _init_timer_state() -> None:
    defaults = {
        "timer_running": False,
        "timer_paused": False,
        "timer_mode": "Standard Timer",
        "timer_phase": "Focus",  # Focus or Break (for Pomodoro)
        "timer_started_epoch": None,
        "timer_started_iso": None,
        "timer_focused_acc": 0.0,
        "timer_paused_acc": 0.0,
        "timer_last_tick": None,
        "timer_subject_id": None,
        "timer_topic_id": None,
        "timer_chime_pending": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _sync_timer_clock() -> tuple[int, int]:
    """Update accumulated focused/paused seconds up to current timestamp."""
    now = time.time()
    last = st.session_state.get("timer_last_tick")
    if st.session_state.get("timer_running") and last is not None:
        delta = max(0.0, now - float(last))
        if st.session_state.get("timer_paused"):
            st.session_state["timer_paused_acc"] += delta
        else:
            st.session_state["timer_focused_acc"] += delta
        st.session_state["timer_last_tick"] = now

    focused = int(st.session_state["timer_focused_acc"])
    paused = int(st.session_state["timer_paused_acc"])
    return focused, paused


def _play_pomodoro_chime() -> None:
    """Play a gentle Web Audio chime & optional browser notification on Pomodoro transition."""
    st.iframe(
        """
        <script>
        try {
            const ctx = new (window.AudioContext || window.webkitAudioContext)();
            const osc = ctx.createOscillator();
            const gain = ctx.createGain();
            osc.type = 'sine';
            osc.frequency.setValueAtTime(660, ctx.currentTime);
            osc.frequency.exponentialRampToValueAtTime(880, ctx.currentTime + 0.25);
            gain.gain.setValueAtTime(0.15, ctx.currentTime);
            gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.6);
            osc.connect(gain);
            gain.connect(ctx.destination);
            osc.start();
            osc.stop(ctx.currentTime + 0.65);
            if ("Notification" in window && Notification.permission === "granted") {
                new Notification("StudyMate AI Pomodoro", { body: "Timer phase completed! Great focus." });
            }
        } catch(e) {}
        </script>
        """,
        height=1,
    )


def render_tracker_page(user_id: int) -> None:
    """Render the Live Study Timer, Pomodoro mode, and study metrics."""
    _init_timer_state()
    st.title("⏱️ Live Study Tracker")
    st.caption("Track real-time focused study time, pauses, Pomodoro cycles, streaks, and productive hours.")

    subjects = db.get_subjects(user_id)
    if not subjects:
        render_empty_state(
            "No Subjects Available to Track",
            "Create at least one custom subject in 'Subjects & Marks' (or load demo data) to start your live study timer.",
            "⏱️",
        )
        return

    sub_options = {s["name"]: s["id"] for s in subjects}
    sub_names = list(sub_options.keys())

    c_sub, c_top, c_mode = st.columns([1.4, 1.4, 1.2])
    is_active = bool(st.session_state["timer_running"])

    chosen_sub = c_sub.selectbox("Subject", sub_names, disabled=is_active)
    chosen_sid = sub_options[chosen_sub]

    topics = db.get_topics(user_id, chosen_sid)
    topic_options: dict[str, int | None] = {"General Study": None}
    for t in topics:
        topic_options[t["name"]] = t["id"]
    chosen_topic_name = c_top.selectbox("Topic / Chapter", list(topic_options.keys()), disabled=is_active)
    chosen_tid = topic_options[chosen_topic_name]

    mode = c_mode.radio(
        "Timer Mode",
        ["Standard Timer", "Pomodoro (25m / 5m)"],
        horizontal=True,
        disabled=is_active,
        index=0 if st.session_state["timer_mode"] == "Standard Timer" else 1,
    )
    if not is_active:
        st.session_state["timer_mode"] = mode

    @st.fragment(run_every="1s" if st.session_state["timer_running"] and not st.session_state["timer_paused"] else None)
    def live_clock_fragment() -> None:
        focused, paused = _sync_timer_clock()
        total = focused + paused

        if st.session_state["timer_mode"].startswith("Pomodoro"):
            phase = st.session_state["timer_phase"]
            target_len = POMODORO_FOCUS_SECONDS if phase == "Focus" else POMODORO_BREAK_SECONDS
            remaining = max(0, target_len - (focused if phase == "Focus" else 0))
            display_time = format_duration(remaining)
            subtitle = f"Pomodoro Phase: {phase} ({'25 min' if phase == 'Focus' else '5 min'}) | Focused: {format_duration(focused)} | Paused: {format_duration(paused)}"
            if st.session_state["timer_running"] and remaining == 0 and phase == "Focus":
                st.session_state["timer_chime_pending"] = True
                st.success("🎉 25-minute Pomodoro Focus block complete! Take a 5-minute break or Save Session.")
        else:
            display_time = format_duration(focused)
            subtitle = f"Focused: {format_duration(focused)} | Paused: {format_duration(paused)} | Total Session: {format_duration(total)}"

        status_lbl = (
            "PAUSED"
            if st.session_state["timer_paused"]
            else ("LIVE TRACKING" if st.session_state["timer_running"] else "READY")
        )
        st.markdown(
            f"""
            <div class="sm-timer-display">
                <div style="font-size:0.85rem; font-weight:700; letter-spacing:0.15em; color:var(--sm-muted);">{status_lbl}</div>
                <div>{display_time}</div>
                <div style="font-size:0.86rem; font-weight:500; color:var(--sm-muted); margin-top:0.35rem;">{subtitle}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    live_clock_fragment()
    if st.session_state.pop("timer_chime_pending", False):
        _play_pomodoro_chime()

    b1, b2, b3, b4 = st.columns(4)
    if not st.session_state["timer_running"]:
        if b1.button("▶️ Start Study", type="primary", use_container_width=True):
            now_dt = datetime.now()
            st.session_state["timer_running"] = True
            st.session_state["timer_paused"] = False
            st.session_state["timer_phase"] = "Focus"
            st.session_state["timer_started_epoch"] = time.time()
            st.session_state["timer_started_iso"] = now_dt.strftime("%Y-%m-%d %H:%M:%S")
            st.session_state["timer_focused_acc"] = 0.0
            st.session_state["timer_paused_acc"] = 0.0
            st.session_state["timer_last_tick"] = time.time()
            st.session_state["timer_subject_id"] = chosen_sid
            st.session_state["timer_topic_id"] = chosen_tid
            st.rerun()
    else:
        if not st.session_state["timer_paused"]:
            if b1.button("⏸️ Pause", use_container_width=True):
                _sync_timer_clock()
                st.session_state["timer_paused"] = True
                st.rerun()
        else:
            if b1.button("▶️ Resume", type="primary", use_container_width=True):
                _sync_timer_clock()
                st.session_state["timer_paused"] = False
                st.rerun()

        if st.session_state["timer_mode"].startswith("Pomodoro"):
            next_phase = "Break" if st.session_state["timer_phase"] == "Focus" else "Focus"
            if b2.button(f"🔄 Switch to {next_phase}", use_container_width=True):
                st.session_state["timer_phase"] = next_phase
                st.rerun()

        if b3.button("⏹️ Stop & Save Session", type="primary", use_container_width=True):
            focused, paused = _sync_timer_clock()
            total = focused + paused
            ended_iso = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            started_iso = st.session_state.get("timer_started_iso") or ended_iso
            # Save at least 1 second if stopped immediately during a live exhibition demo
            save_focused = max(1, focused) if total >= 1 else 60
            db.add_study_session(
                user_id=user_id,
                subject_id=st.session_state["timer_subject_id"] or chosen_sid,
                topic_id=st.session_state["timer_topic_id"],
                mode="Pomodoro" if st.session_state["timer_mode"].startswith("Pomodoro") else "Timer",
                focused_seconds=save_focused,
                paused_seconds=paused,
                total_seconds=save_focused + paused,
                started_at=started_iso,
                ended_at=ended_iso,
            )
            st.session_state["timer_running"] = False
            st.session_state["timer_paused"] = False
            st.session_state["timer_focused_acc"] = 0.0
            st.session_state["timer_paused_acc"] = 0.0
            st.success(f"Saved {format_duration(save_focused)} of focused study!")
            st.rerun()

        if b4.button("✖️ Discard", use_container_width=True):
            st.session_state["timer_running"] = False
            st.session_state["timer_paused"] = False
            st.session_state["timer_focused_acc"] = 0.0
            st.session_state["timer_paused_acc"] = 0.0
            st.rerun()

    # Quick manual log expander (handy for backfilling study sessions)
    with st.expander("➕ Log Completed Study Session Manually"):
        with st.form("manual_session_form"):
            mc1, mc2, mc3, mc4 = st.columns(4)
            m_sub = mc1.selectbox("Subject", sub_names, key="man_sub")
            m_mins = mc2.number_input("Focused Minutes", 5, 600, 45, 5)
            m_pause = mc3.number_input("Paused Minutes", 0, 120, 5, 5)
            m_date = mc4.date_input("Study Date", value=date.today())
            m_hour = st.slider("Start Hour (24h)", 0, 23, datetime.now().hour)
            if st.form_submit_button("Save Manual Session", use_container_width=True):
                start_dt = datetime.combine(m_date, datetime.min.time()).replace(hour=m_hour)
                f_sec = int(m_mins) * 60
                p_sec = int(m_pause) * 60
                end_dt = start_dt + timedelta(seconds=f_sec + p_sec)
                db.add_study_session(
                    user_id=user_id,
                    subject_id=sub_options[m_sub],
                    topic_id=None,
                    mode="Manual",
                    focused_seconds=f_sec,
                    paused_seconds=p_sec,
                    total_seconds=f_sec + p_sec,
                    started_at=start_dt.strftime("%Y-%m-%d %H:%M:%S"),
                    ended_at=end_dt.strftime("%Y-%m-%d %H:%M:%S"),
                    study_date=m_date.strftime("%Y-%m-%d"),
                )
                st.success("Manual study session logged!")
                st.rerun()

    st.divider()
    stats = compute_study_stats(user_id)

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Today's Study", format_hours_short(stats["today_seconds"]), "Focused time today", "#6366F1")
    with k2:
        render_kpi_card("Weekly Study", format_hours_short(stats["week_seconds"]), "Last 7 days", "#10B981")
    with k3:
        render_kpi_card("Monthly Study", format_hours_short(stats["month_seconds"]), "Last 30 days", "#06B6D4")
    with k4:
        render_kpi_card("Study Streak", f"🔥 {stats['current_streak']} days", f"Best: {stats['best_streak']} days", "#F59E0B")

    i1, i2, i3 = st.columns(3)
    with i1:
        render_kpi_card("Most Productive Time", stats["productive_time"], "Peak focus window", "#8B5CF6")
    with i2:
        render_kpi_card("Best Subject", stats["best_subject"], "Highest performance & focus", "#10B981")
    with i3:
        render_kpi_card("Weakest Subject", stats["weakest_subject"], "Needs extra study hours", "#EF4444")

    if not stats["subject_df"].empty:
        col_l, col_r = st.columns(2)
        with col_l:
            st.subheader("Subject-Wise Study Time")
            st.dataframe(
                stats["subject_df"][["subject_name", "hours"]].rename(
                    columns={"subject_name": "Subject", "hours": "Focused Hours"}
                ),
                use_container_width=True,
                hide_index=True,
            )
        with col_r:
            st.subheader("Topic-Wise Study Time")
            st.dataframe(
                stats["topic_df"][["subject_name", "topic_label", "hours"]].rename(
                    columns={"subject_name": "Subject", "topic_label": "Topic", "hours": "Focused Hours"}
                ),
                use_container_width=True,
                hide_index=True,
            )

    recent_sessions = db.get_study_sessions(user_id)[:10]
    if recent_sessions:
        st.subheader("Recent Study Sessions")
        rec_df = pd.DataFrame(recent_sessions)[
            ["study_date", "subject_name", "topic_name", "mode", "focused_seconds", "paused_seconds"]
        ]
        rec_df["topic_name"] = rec_df["topic_name"].fillna("General Study")
        rec_df["Focused"] = rec_df["focused_seconds"].apply(format_duration)
        rec_df["Paused"] = rec_df["paused_seconds"].apply(format_duration)
        st.dataframe(
            rec_df[["study_date", "subject_name", "topic_name", "mode", "Focused", "Paused"]].rename(
                columns={"study_date": "Date", "subject_name": "Subject", "topic_name": "Topic", "mode": "Mode"}
            ),
            use_container_width=True,
            hide_index=True,
        )
