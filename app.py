"""Main Streamlit entrypoint for StudyMate AI."""

from __future__ import annotations

from datetime import date

import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

import database as db
from ai_tutor import render_ai_tutor_page
from analytics import render_analytics_page
from auth import logout, render_auth_page
from documents import render_documents_page
from planner import render_planner_page
from prediction import get_student_predictions, render_prediction_page
from reminders import get_due_reminders, inject_pwa_head_tags, render_reminders_page
from subjects import render_subjects_page
from tracker import compute_study_stats, render_tracker_page
from utils import (
    format_hours_short,
    get_local_ip,
    inject_theme_css,
    plotly_theme,
    render_badge,
    render_empty_state,
    render_kpi_card,
)

load_dotenv()

from streamlit.runtime.scriptrunner_utils.script_run_context import get_script_run_ctx

# Allow running `python app.py` directly (e.g. PyCharm's Run button) without manual terminal commands
if __name__ == "__main__" and get_script_run_ctx() is None:
    import subprocess
    import sys

    subprocess.run(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            __file__,
            "--server.address",
            "0.0.0.0",
            "--server.port",
            "8501",
        ],
        check=False,
    )
    sys.exit(0)

st.set_page_config(
    page_title="StudyMate AI",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

db.init_db()

if "theme_mode" not in st.session_state:
    st.session_state["theme_mode"] = "Dark"

inject_theme_css(st.session_state["theme_mode"])
inject_pwa_head_tags()


def render_dashboard_page(user: dict) -> None:
    """Render the personalized Overview Dashboard for the logged-in student."""
    user_id = int(user["id"])
    st.title(f"👋 Welcome back, {user['name']}")
    st.caption("Your personalized academic command center — live study stats, ML exam readiness, reminders, and daily tasks.")

    subjects = db.get_subjects(user_id)
    if not subjects:
        render_empty_state(
            "Your StudyMate AI Workspace is Ready!",
            "You have no fixed subjects — start by creating your own custom subjects, chapters, and exam dates in 'Subjects & Marks', "
            "or click 'Load Demo Data' in the sidebar for an instant exhibition walkthrough.",
            "🎓",
        )
        c1, c2, c3 = st.columns(3)
        with c1:
            render_kpi_card("Step 1", "Add Subjects", "Create custom subjects, exam dates & syllabus topics", "#6366F1")
        with c2:
            render_kpi_card("Step 2", "Track Study", "Use Live Timer or Pomodoro (25/5) to log focus", "#10B981")
        with c3:
            render_kpi_card("Step 3", "AI & Predictions", "Predict exam scores, generate plans & ask Claude", "#EC4899")
        return

    stats = compute_study_stats(user_id)
    preds = get_student_predictions(user_id)
    pred_df = preds["subject_predictions"]
    risk_lbl, risk_col, risk_ico = preds["overall_risk"]

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card(
            "Today / Weekly Study",
            format_hours_short(stats["today_seconds"]),
            f"This week: {format_hours_short(stats['week_seconds'])}",
            "#6366F1",
        )
    with k2:
        render_kpi_card(
            "Study Streak",
            f"🔥 {stats['current_streak']} days",
            f"Peak window: {stats['productive_time']}",
            "#F59E0B",
        )
    with k3:
        render_kpi_card(
            "Predicted Score",
            f"{preds['overall_predicted']:.1f}%",
            f"{risk_ico} {risk_lbl}",
            risk_col,
        )
    with k4:
        render_kpi_card(
            "Exam Readiness",
            f"{preds['overall_readiness']:.1f}%",
            f"Best: {stats['best_subject']} | Weak: {stats['weakest_subject']}",
            "#10B981",
        )

    col_left, col_right = st.columns([1.4, 1])
    with col_left:
        st.subheader("📈 Predicted vs Target Marks")
        if not pred_df.empty:
            pt = plotly_theme(st.session_state["theme_mode"])
            fig = go.Figure()
            fig.add_bar(name="Predicted %", x=pred_df["subject_name"], y=pred_df["predicted_score"], marker_color="#10B981")
            fig.add_bar(name="Target %", x=pred_df["subject_name"], y=pred_df["target_marks"], marker_color="#6366F1")
            fig.update_layout(
                barmode="group",
                template=pt["template"],
                paper_bgcolor=pt["paper_bgcolor"],
                plot_bgcolor=pt["plot_bgcolor"],
                yaxis=dict(range=[0, 105], title="Marks %"),
                margin=dict(t=15, b=15),
                height=310,
            )
            st.plotly_chart(fig, use_container_width=True)

        st.subheader("📚 Subject Mastery & Countdown")
        for _, r in pred_df.iterrows():
            days_txt = f"{int(r['days_remaining'])}d left" if r["has_exam_date"] else "No exam date"
            st.markdown(
                f"""
                <div class="sm-card" style="border-left:4px solid {r['color']}; padding:0.75rem 1rem;">
                    <div style="display:flex; justify-content:space-between; flex-wrap:wrap; gap:0.4rem;">
                        <b>{r['subject_name']}</b>
                        <span>
                            {render_badge(f"{r['risk_emoji']} {r['predicted_score']:.1f}%", r['risk_color'])}
                            &nbsp;{render_badge(days_txt, '#06B6D4')}
                        </span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.progress(min(1.0, float(r["topic_completion_pct"]) / 100.0), text=f"Syllabus Completion: {r['topic_completion_pct']:.0f}%")

    with col_right:
        st.subheader("🔔 Active Reminders")
        active_reminders = get_due_reminders(user_id)
        if not active_reminders:
            st.info("No active reminders right now. Visit 'Reminders & PWA' to create or auto-generate alerts.")
        else:
            for rem in active_reminders[:5]:
                st.markdown(
                    f"""
                    <div class="sm-card" style="padding:0.75rem 1rem;">
                        <div><b>{rem['title']}</b> &nbsp;{render_badge(rem['reminder_type'], '#6366F1')}</div>
                        <div style="font-size:0.82rem; color:var(--sm-muted); margin-top:0.2rem;">
                            Due: {rem['due_at']} {('— ' + rem['message']) if rem['message'] else ''}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        st.subheader("🗓️ Today's Study Plan")
        today_plan = db.get_study_plan(user_id, date.today().strftime("%Y-%m-%d"))
        if not today_plan:
            st.info("No study plan generated for today yet. Open 'Smart Study Planner' to create one in 1 click.")
        else:
            for t in today_plan[:5]:
                mark = "✅" if t["is_completed"] else "⬜"
                st.markdown(
                    f"{mark} **{t['subject_name']}** — {t['topic_name'] or 'General'} "
                    f"(*{t['activity']}*, {t['recommended_minutes']} min)"
                )

        st.subheader("📄 Study Packs (Books & Slides)")
        docs = db.get_study_documents(user_id)
        if not docs:
            st.info("Upload PDFs, Word notes, or PPT slides in 'Books & Docs' for calm summaries & auto-quizzes.")
        else:
            for d in docs[:3]:
                st.markdown(f"📘 **{d['filename']}** ({d['subject_name']}) — *{d['word_count']} words*")


def main() -> None:
    user = st.session_state.get("user")
    if not user:
        render_auth_page()
        return

    user_id = int(user["id"])

    with st.sidebar:
        st.markdown(f"### 🎓 StudyMate AI")
        st.caption(f"Signed in as **{user['name']}**\n\n`{user['email']}`")

        is_dark = st.toggle("🌙 Dark Mode", value=(st.session_state["theme_mode"] == "Dark"))
        new_theme = "Dark" if is_dark else "Light"
        if new_theme != st.session_state["theme_mode"]:
            st.session_state["theme_mode"] = new_theme
            st.rerun()

        st.divider()
        st.caption("Exhibition & Demo Tools")
        if st.button("✨ Load Demo Data", use_container_width=True):
            loaded = db.load_demo_data(user_id)
            if loaded:
                st.success("Sample subjects, topics, sessions, marks & reminders loaded!")
                st.rerun()
            else:
                st.info("You already have custom subjects. Reset first if you want fresh demo data.")

        with st.expander("🧹 Reset My Study Data"):
            confirm_reset = st.checkbox("Confirm clearing all my subjects & logs")
            if st.button("Reset Data", disabled=not confirm_reset, use_container_width=True):
                db.clear_user_data(user_id)
                st.warning("All study data cleared. Account remains active.")
                st.rerun()

        st.divider()
        lan_ip = get_local_ip()
        if lan_ip and lan_ip != "127.0.0.1":
            st.caption(f"📱 **Mobile (Same Wi-Fi):**\n`http://{lan_ip}:8501`")

        if st.button("🚪 Logout", use_container_width=True):
            logout()
            st.rerun()

    # Multipage navigation via st.navigation + st.Page
    theme_mode = st.session_state["theme_mode"]
    pages = [
        st.Page(lambda: render_dashboard_page(user), title="Dashboard", icon=":material/dashboard:", url_path="dashboard", default=True),
        st.Page(lambda: render_subjects_page(user_id), title="Subjects & Marks", icon=":material/menu_book:", url_path="subjects"),
        st.Page(lambda: render_documents_page(user_id), title="Books & Docs", icon=":material/description:", url_path="documents"),
        st.Page(lambda: render_tracker_page(user_id), title="Live Study Timer", icon=":material/timer:", url_path="tracker"),
        st.Page(lambda: render_prediction_page(user_id, theme_mode), title="AI Predictions", icon=":material/psychology:", url_path="predictions"),
        st.Page(lambda: render_ai_tutor_page(user_id), title="AI Study Tutor", icon=":material/smart_toy:", url_path="tutor"),
        st.Page(lambda: render_planner_page(user_id), title="Smart Study Planner", icon=":material/event_note:", url_path="planner"),
        st.Page(lambda: render_reminders_page(user_id), title="Reminders & PWA", icon=":material/notifications_active:", url_path="reminders"),
        st.Page(lambda: render_analytics_page(user, theme_mode), title="Analytics & Reports", icon=":material/analytics:", url_path="analytics"),
    ]
    nav = st.navigation(pages)
    nav.run()


if __name__ == "__main__":
    main()
