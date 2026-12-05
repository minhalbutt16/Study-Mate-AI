"""Custom subjects, chapters/topics, and student performance management."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import pandas as pd
import streamlit as st

import database as db
from utils import (
    DIFFICULTY_LEVELS,
    RECORD_TYPES,
    SUBJECT_COLORS,
    TOPIC_STATUSES,
    days_until,
    render_badge,
    render_empty_state,
)


def get_subject_performance_summary(user_id: int) -> pd.DataFrame:
    """Aggregate subjects, topic completion, study hours, and marks per subject."""
    subjects = db.get_subjects(user_id)
    if not subjects:
        return pd.DataFrame()

    topics = db.get_topics(user_id)
    sessions = db.get_study_sessions(user_id)
    records = db.get_performance_records(user_id)

    topics_df = pd.DataFrame(topics) if topics else pd.DataFrame()
    sessions_df = pd.DataFrame(sessions) if sessions else pd.DataFrame()
    records_df = pd.DataFrame(records) if records else pd.DataFrame()

    rows: list[dict[str, Any]] = []
    for sub in subjects:
        sid = sub["id"]
        sub_topics = topics_df[topics_df["subject_id"] == sid] if not topics_df.empty else pd.DataFrame()
        sub_sessions = sessions_df[sessions_df["subject_id"] == sid] if not sessions_df.empty else pd.DataFrame()
        sub_records = records_df[records_df["subject_id"] == sid] if not records_df.empty else pd.DataFrame()

        topic_count = len(sub_topics)
        avg_topic_completion = float(sub_topics["completion_pct"].mean()) if topic_count else 0.0
        total_revisions = int(sub_topics["revision_count"].sum()) if topic_count else 0
        total_hours = float(sub_sessions["focused_seconds"].sum()) / 3600.0 if not sub_sessions.empty else 0.0

        # Weekly hours (last 7 days)
        week_cutoff = (date.today() - timedelta(days=7)).strftime("%Y-%m-%d")
        if not sub_sessions.empty:
            recent_sessions = sub_sessions[sub_sessions["study_date"] >= week_cutoff]
            weekly_hours = float(recent_sessions["focused_seconds"].sum()) / 3600.0
        else:
            weekly_hours = 0.0

        if not sub_records.empty:
            quizzes = sub_records[sub_records["record_type"] == "Quiz"]
            assignments = sub_records[sub_records["record_type"] == "Assignment"]
            prev_exams = sub_records[sub_records["record_type"] == "Previous Exam"]
            avg_quiz = float(quizzes["percentage"].mean()) if not quizzes.empty else float(sub_records["percentage"].mean())
            avg_assignment = float(assignments["percentage"].mean()) if not assignments.empty else avg_quiz
            prev_exam_score = float(prev_exams["percentage"].mean()) if not prev_exams.empty else avg_quiz
            overall_avg = float(sub_records["percentage"].mean())
            avg_attendance = float(sub_records["attendance_pct"].mean())
            avg_confidence = float(sub_records["self_confidence"].mean())
            has_marks = True
        else:
            avg_quiz = 0.0
            avg_assignment = 0.0
            prev_exam_score = 0.0
            overall_avg = 0.0
            avg_attendance = 100.0
            avg_confidence = 5.0
            has_marks = False

        # Trend: compare latest record vs earlier records
        trend = "Stable"
        if not sub_records.empty and len(sub_records) >= 2:
            ordered = sub_records.sort_values(["recorded_at", "id"])
            delta = float(ordered.iloc[-1]["percentage"]) - float(ordered.iloc[:-1]["percentage"].mean())
            if delta >= 3.0:
                trend = "Improving ↑"
            elif delta <= -3.0:
                trend = "Declining ↓"

        rem_days = days_until(sub.get("exam_date"))
        rows.append(
            {
                "subject_id": sid,
                "subject_name": sub["name"],
                "exam_date": sub.get("exam_date") or "",
                "days_remaining": rem_days if rem_days is not None else 30,
                "has_exam_date": rem_days is not None,
                "target_marks": float(sub["target_marks"]),
                "difficulty": sub["difficulty"],
                "color": sub.get("color", "#6366F1"),
                "topic_count": topic_count,
                "topic_completion_pct": round(avg_topic_completion, 1),
                "revision_count": total_revisions,
                "total_study_hours": round(total_hours, 2),
                "weekly_study_hours": round(weekly_hours, 2),
                "avg_quiz_score": round(avg_quiz, 1),
                "assignment_completion": round(avg_assignment, 1),
                "previous_exam_score": round(prev_exam_score, 1),
                "overall_avg": round(overall_avg, 1),
                "attendance_pct": round(avg_attendance, 1),
                "self_confidence": round(avg_confidence, 1),
                "has_marks": has_marks,
                "trend": trend,
            }
        )
    return pd.DataFrame(rows)


def render_subjects_page(user_id: int) -> None:
    """Render custom subjects, chapters/topics, and performance record tabs."""
    st.title("📚 Subjects, Topics & Performance")
    st.caption("Create your own subjects, chapters, exam dates, targets, and academic records.")

    tab_sub, tab_top, tab_perf = st.tabs(
        ["📘 Custom Subjects", "🗂️ Chapters & Topics", "📝 Marks & Performance"]
    )

    # ------------------------------------------------------------------
    # Tab 1: Custom Subjects CRUD
    # ------------------------------------------------------------------
    with tab_sub:
        with st.expander("➕ Add New Custom Subject", expanded=not bool(db.get_subjects(user_id))):
            with st.form("add_subject_form", clear_on_submit=True):
                c1, c2 = st.columns([2, 1])
                name = c1.text_input("Subject Name *", placeholder="e.g., Organic Chemistry, Machine Learning, Microeconomics")
                difficulty = c2.selectbox("Subject Difficulty", DIFFICULTY_LEVELS, index=1)

                c3, c4, c5 = st.columns([1.2, 1, 1])
                exam_date_val = c3.date_input("Exam Date", value=date.today() + timedelta(days=21))
                include_date = c3.checkbox("Set Exam Date", value=True)
                target_marks = c4.number_input("Target Marks (%)", min_value=1.0, max_value=100.0, value=85.0, step=1.0)
                color = c5.color_picker("Accent Color", value=SUBJECT_COLORS[len(db.get_subjects(user_id)) % len(SUBJECT_COLORS)])

                if st.form_submit_button("Add Subject", type="primary", use_container_width=True):
                    if not name.strip():
                        st.error("Subject name cannot be empty.")
                    else:
                        db.add_subject(
                            user_id=user_id,
                            name=name,
                            exam_date=exam_date_val.strftime("%Y-%m-%d") if include_date else None,
                            target_marks=target_marks,
                            difficulty=difficulty,
                            color=color,
                        )
                        st.success(f"Added custom subject '{name.strip()}'.")
                        st.rerun()

        summary_df = get_subject_performance_summary(user_id)
        if summary_df.empty:
            render_empty_state(
                "No Subjects Created Yet",
                "Add your own subjects above (e.g., Physics, Calculus, Biology, Marketing) or load optional demo data from the sidebar.",
                "📘",
            )
        else:
            for _, row in summary_df.iterrows():
                sid = int(row["subject_id"])
                rem = days_until(row["exam_date"]) if row["has_exam_date"] else None
                countdown_txt = (
                    f"{rem} days left" if rem is not None and rem >= 0
                    else ("Exam passed" if rem is not None else "No exam date")
                )
                avg_txt = f"{row['overall_avg']:.1f}%" if row["has_marks"] else "No marks yet"
                diff_color = {"Easy": "#10B981", "Medium": "#F59E0B", "Hard": "#EF4444"}.get(row["difficulty"], "#6366F1")

                st.markdown(
                    f"""
                    <div class="sm-card" style="border-left: 5px solid {row['color']};">
                        <div style="display:flex; justify-content:space-between; flex-wrap:wrap; gap:0.5rem; align-items:center;">
                            <div>
                                <span style="font-size:1.15rem; font-weight:800;">{row['subject_name']}</span>
                                &nbsp;{render_badge(row['difficulty'], diff_color)}
                                &nbsp;{render_badge(countdown_txt, '#06B6D4')}
                            </div>
                            <div style="font-size:0.9rem; color:var(--sm-muted);">
                                Target: <b>{row['target_marks']:.0f}%</b> &nbsp;|&nbsp;
                                Avg: <b>{avg_txt}</b> ({row['trend']}) &nbsp;|&nbsp;
                                Study: <b>{row['total_study_hours']:.1f}h</b>
                            </div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.progress(min(1.0, float(row["topic_completion_pct"]) / 100.0), text=f"Topic Completion: {row['topic_completion_pct']:.1f}% ({int(row['topic_count'])} topics)")

                with st.expander(f"✏️ Edit or Delete — {row['subject_name']}"):
                    with st.form(f"edit_sub_{sid}"):
                        ec1, ec2 = st.columns([2, 1])
                        new_name = ec1.text_input("Subject Name", value=row["subject_name"])
                        new_diff = ec2.selectbox(
                            "Difficulty",
                            DIFFICULTY_LEVELS,
                            index=DIFFICULTY_LEVELS.index(row["difficulty"]) if row["difficulty"] in DIFFICULTY_LEVELS else 1,
                        )
                        ec3, ec4, ec5 = st.columns([1.2, 1, 1])
                        default_dt = (
                            date.fromisoformat(row["exam_date"][:10])
                            if row["has_exam_date"]
                            else date.today() + timedelta(days=14)
                        )
                        new_date = ec3.date_input("Exam Date", value=default_dt)
                        keep_date = ec3.checkbox("Include Exam Date", value=bool(row["has_exam_date"]), key=f"kd_{sid}")
                        new_target = ec4.number_input("Target Marks (%)", 1.0, 100.0, float(row["target_marks"]), 1.0)
                        new_color = ec5.color_picker("Color", value=row["color"])

                        b1, b2 = st.columns(2)
                        if b1.form_submit_button("💾 Save Changes", use_container_width=True):
                            if new_name.strip():
                                db.update_subject(
                                    user_id,
                                    sid,
                                    new_name,
                                    new_date.strftime("%Y-%m-%d") if keep_date else None,
                                    new_target,
                                    new_diff,
                                    new_color,
                                )
                                st.success("Subject updated.")
                                st.rerun()
                        if b2.form_submit_button("🗑️ Delete Subject", use_container_width=True):
                            db.delete_subject(user_id, sid)
                            st.warning(f"Deleted '{row['subject_name']}'.")
                            st.rerun()

    # ------------------------------------------------------------------
    # Tab 2: Chapters & Topics CRUD
    # ------------------------------------------------------------------
    with tab_top:
        subjects = db.get_subjects(user_id)
        if not subjects:
            render_empty_state(
                "Create a Subject First",
                "Add at least one custom subject in the 'Custom Subjects' tab before adding chapters or topics.",
                "🗂️",
            )
        else:
            sub_map = {s["name"]: s["id"] for s in subjects}
            selected_sub_name = st.selectbox("Select Subject for Chapters / Topics", list(sub_map.keys()), key="topic_sub_sel")
            selected_sid = sub_map[selected_sub_name]

            with st.expander(f"➕ Add Topic / Chapter to {selected_sub_name}", expanded=True):
                with st.form("add_topic_form", clear_on_submit=True):
                    tc1, tc2, tc3 = st.columns([2, 1, 1])
                    t_name = tc1.text_input("Topic / Chapter Name *", placeholder="e.g., Chapter 3: Thermodynamics")
                    t_diff = tc2.selectbox("Difficulty", DIFFICULTY_LEVELS, index=1)
                    t_status = tc3.selectbox("Status", TOPIC_STATUSES, index=0)

                    tc4, tc5 = st.columns(2)
                    t_pct = tc4.slider("Completion (%)", 0, 100, 0, 5)
                    t_rev = tc5.number_input("Revision Count", min_value=0, max_value=50, value=0, step=1)
                    t_notes = st.text_area("Notes / Syllabus Text", placeholder="Paste syllabus bullet points, key formulas, or study notes...")

                    if st.form_submit_button("Add Topic", type="primary", use_container_width=True):
                        if not t_name.strip():
                            st.error("Topic name is required.")
                        else:
                            db.add_topic(
                                user_id=user_id,
                                subject_id=selected_sid,
                                name=t_name,
                                difficulty=t_diff,
                                status=t_status,
                                completion_pct=t_pct,
                                revision_count=t_rev,
                                notes=t_notes,
                            )
                            st.success(f"Added topic '{t_name.strip()}'.")
                            st.rerun()

            topics = db.get_topics(user_id, selected_sid)
            if not topics:
                render_empty_state(
                    f"No Topics in {selected_sub_name}",
                    "Add chapters or syllabus topics above to track completion, revisions, and AI study guidance.",
                    "📄",
                )
            else:
                for topic in topics:
                    tid = topic["id"]
                    st.markdown(
                        f"""
                        <div class="sm-card">
                            <div style="display:flex; justify-content:space-between; flex-wrap:wrap; gap:0.5rem;">
                                <div>
                                    <b>{topic['name']}</b> &nbsp;
                                    {render_badge(topic['difficulty'], '#F59E0B')} &nbsp;
                                    {render_badge(topic['status'], '#6366F1')}
                                </div>
                                <div style="font-size:0.86rem; color:var(--sm-muted);">
                                    Completion: <b>{topic['completion_pct']:.0f}%</b> &nbsp;|&nbsp;
                                    Revisions: <b>{topic['revision_count']}</b>
                                </div>
                            </div>
                            {"<div style='margin-top:0.45rem; font-size:0.88rem; color:var(--sm-muted);'>" + topic['notes'][:220] + ("..." if len(topic['notes']) > 220 else "") + "</div>" if topic["notes"] else ""}
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    with st.expander(f"✏️ Edit / Update Progress — {topic['name']}"):
                        with st.form(f"edit_topic_{tid}"):
                            ec1, ec2, ec3 = st.columns([2, 1, 1])
                            et_name = ec1.text_input("Topic Name", value=topic["name"])
                            et_diff = ec2.selectbox(
                                "Difficulty",
                                DIFFICULTY_LEVELS,
                                index=DIFFICULTY_LEVELS.index(topic["difficulty"]) if topic["difficulty"] in DIFFICULTY_LEVELS else 1,
                            )
                            et_status = ec3.selectbox(
                                "Status",
                                TOPIC_STATUSES,
                                index=TOPIC_STATUSES.index(topic["status"]) if topic["status"] in TOPIC_STATUSES else 0,
                            )
                            ec4, ec5 = st.columns(2)
                            et_pct = ec4.slider("Completion %", 0, 100, int(topic["completion_pct"]), 5)
                            et_rev = ec5.number_input("Revision Count", 0, 100, int(topic["revision_count"]), 1)
                            et_notes = st.text_area("Notes / Syllabus", value=topic["notes"])

                            b1, b2 = st.columns(2)
                            if b1.form_submit_button("💾 Update Topic", use_container_width=True):
                                if et_name.strip():
                                    db.update_topic(user_id, tid, et_name, et_diff, et_status, et_pct, et_rev, et_notes)
                                    st.success("Topic updated.")
                                    st.rerun()
                            if b2.form_submit_button("🗑️ Delete Topic", use_container_width=True):
                                db.delete_topic(user_id, tid)
                                st.warning("Topic deleted.")
                                st.rerun()

    # ------------------------------------------------------------------
    # Tab 3: Performance Data (Quizzes, Assignments, Exams, Confidence)
    # ------------------------------------------------------------------
    with tab_perf:
        subjects = db.get_subjects(user_id)
        if not subjects:
            render_empty_state(
                "Add a Subject Before Recording Marks",
                "Create a subject first, then record your quizzes, assignments, previous exam scores, attendance, and confidence.",
                "📊",
            )
        else:
            sub_map = {s["name"]: s["id"] for s in subjects}
            with st.expander("➕ Log Quiz / Assignment / Exam Marks", expanded=True):
                with st.form("add_perf_form", clear_on_submit=True):
                    pc1, pc2, pc3 = st.columns([1.4, 1, 1.6])
                    p_sub = pc1.selectbox("Subject", list(sub_map.keys()))
                    p_type = pc2.selectbox("Assessment Type", RECORD_TYPES)
                    p_title = pc3.text_input("Title *", placeholder="e.g., Quiz 1, Assignment 2, Midterm")

                    pc4, pc5, pc6, pc7 = st.columns(4)
                    p_score = pc4.number_input("Obtained Marks", min_value=0.0, max_value=1000.0, value=75.0, step=1.0)
                    p_max = pc5.number_input("Total Marks", min_value=1.0, max_value=1000.0, value=100.0, step=1.0)
                    p_att = pc6.slider("Attendance (%)", 0, 100, 90)
                    p_conf = pc7.slider("Self-Confidence (1-10)", 1, 10, 6)

                    if st.form_submit_button("Save Performance Record", type="primary", use_container_width=True):
                        if not p_title.strip():
                            st.error("Please provide a title for the assessment.")
                        elif p_score > p_max:
                            st.error("Obtained marks cannot exceed total marks.")
                        else:
                            db.add_performance_record(
                                user_id=user_id,
                                subject_id=sub_map[p_sub],
                                record_type=p_type,
                                title=p_title,
                                score=p_score,
                                max_score=p_max,
                                attendance_pct=p_att,
                                self_confidence=p_conf,
                            )
                            st.success("Performance record saved!")
                            st.rerun()

            summary_df = get_subject_performance_summary(user_id)
            if not summary_df.empty:
                st.subheader("Subject Averages & Trends")
                display_cols = summary_df[
                    [
                        "subject_name",
                        "avg_quiz_score",
                        "assignment_completion",
                        "previous_exam_score",
                        "overall_avg",
                        "attendance_pct",
                        "self_confidence",
                        "topic_completion_pct",
                        "trend",
                    ]
                ].rename(
                    columns={
                        "subject_name": "Subject",
                        "avg_quiz_score": "Quiz Avg %",
                        "assignment_completion": "Assignment %",
                        "previous_exam_score": "Prev Exam %",
                        "overall_avg": "Overall Avg %",
                        "attendance_pct": "Attendance %",
                        "self_confidence": "Confidence /10",
                        "topic_completion_pct": "Topics Done %",
                        "trend": "Trend",
                    }
                )
                st.dataframe(display_cols, use_container_width=True, hide_index=True)

            records = db.get_performance_records(user_id)
            if records:
                st.subheader("Assessment History")
                for rec in records[:25]:
                    c1, c2 = st.columns([5, 1])
                    c1.markdown(
                        f"**{rec['subject_name']}** · {rec['record_type']} — *{rec['title']}*: "
                        f"**{rec['score']:g}/{rec['max_score']:g} ({rec['percentage']:.1f}%)** "
                        f"| Attendance {rec['attendance_pct']:.0f}% | Confidence {rec['self_confidence']}/10"
                    )
                    if c2.button("Delete", key=f"del_rec_{rec['id']}"):
                        db.delete_performance_record(user_id, rec["id"])
                        st.rerun()
            else:
                render_empty_state(
                    "No Performance Marks Logged Yet",
                    "Record quiz marks, assignments, previous exam scores, attendance, and confidence above to unlock AI score predictions.",
                    "📝",
                )
