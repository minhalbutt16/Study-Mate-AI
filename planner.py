"""Smart daily study planner with automatic ML prediction feedback loop."""

from __future__ import annotations

from datetime import date
from typing import Any

import streamlit as st

import database as db
from prediction import DIFFICULTY_TO_NUM, get_student_predictions
from utils import render_badge, render_empty_state


def _pick_activity(completion_pct: float, revision_count: int, days_remaining: int) -> str:
    """Choose the best study activity from the 5 supported planner modes."""
    if completion_pct < 30.0:
        return "Watch Lecture"
    if completion_pct < 60.0:
        return "Practice Questions"
    if days_remaining <= 10 and completion_pct >= 65.0:
        return "Solve Past Paper"
    if revision_count == 0:
        return "Revise"
    return "Take Quiz"


def generate_daily_plan(
    user_id: int,
    available_hours: float = 4.0,
    plan_date: str | None = None,
) -> list[dict[str, Any]]:
    """Generate and persist a prioritized study plan for the given date."""
    target_date = plan_date or date.today().strftime("%Y-%m-%d")
    pred_results = get_student_predictions(user_id)
    pred_df = pred_results["subject_predictions"]
    if pred_df.empty:
        return []

    topics = db.get_topics(user_id)
    topics_by_sub: dict[int, list[dict[str, Any]]] = {}
    for t in topics:
        topics_by_sub.setdefault(t["subject_id"], []).append(t)

    prep_sets = db.get_prep_sets(user_id)
    unattempted_by_sub: set[int] = {
        int(p["subject_id"]) for p in prep_sets if int(p.get("attempts_count", 0)) == 0
    }

    total_minutes = max(30, int(round(available_hours * 60)))
    candidates: list[dict[str, Any]] = []

    for _, sub in pred_df.iterrows():
        sid = int(sub["subject_id"])
        days_rem = max(1, int(sub["days_remaining"]))
        pred_score = float(sub["predicted_score"])
        target_marks = float(sub["target_marks"])
        gap = max(0.0, target_marks - pred_score)
        doc_bonus = 6.0 if sid in unattempted_by_sub else 0.0
        urgency = (100.0 - pred_score) * 1.1 + gap * 0.9 + (40.0 / max(1.0, float(days_rem))) + doc_bonus

        sub_topics = topics_by_sub.get(sid, [])
        if not sub_topics:
            candidates.append(
                {
                    "subject_id": sid,
                    "subject_name": sub["subject_name"],
                    "topic_id": None,
                    "topic_name": "General Subject Review",
                    "activity": "Solve Past Paper" if days_rem <= 10 else "Revise",
                    "priority_score": round(urgency, 2),
                }
            )
            continue

        # Score every topic in this subject so weak/hard/unfinished topics surface first
        scored_topics = []
        for t in sub_topics:
            comp = float(t["completion_pct"])
            diff_w = DIFFICULTY_TO_NUM.get(t["difficulty"], 2.0) * 10.0
            t_priority = urgency + (100.0 - comp) * 0.8 + diff_w - min(5, int(t["revision_count"])) * 4.0
            scored_topics.append((t_priority, t))
        scored_topics.sort(key=lambda item: item[0], reverse=True)

        for t_prio, t in scored_topics[:2]:
            candidates.append(
                {
                    "subject_id": sid,
                    "subject_name": sub["subject_name"],
                    "topic_id": t["id"],
                    "topic_name": t["name"],
                    "activity": _pick_activity(float(t["completion_pct"]), int(t["revision_count"]), days_rem),
                    "priority_score": round(t_prio, 2),
                }
            )

    candidates.sort(key=lambda c: c["priority_score"], reverse=True)
    max_tasks = min(len(candidates), max(2, min(6, total_minutes // 35)))
    selected = candidates[:max_tasks]

    # Allocate available minutes proportionally by priority_score in 15-min increments
    weight_sum = sum(max(1.0, c["priority_score"]) for c in selected)
    allocated = 0
    for idx, item in enumerate(selected):
        if idx == len(selected) - 1:
            mins = max(15, total_minutes - allocated)
        else:
            raw = (max(1.0, item["priority_score"]) / weight_sum) * total_minutes
            mins = max(15, int(round(raw / 15.0) * 15))
            allocated += mins
        item["recommended_minutes"] = mins

    db.replace_study_plan(user_id, target_date, selected)
    return db.get_study_plan(user_id, target_date)


def complete_plan_task(user_id: int, task_id: int, completed: bool) -> dict[str, Any]:
    """Mark a planner task completed/uncompleted and refresh ML predictions."""
    task = db.set_plan_task_completed(user_id, task_id, completed)
    if task and completed and not task["is_completed"]:
        if task.get("topic_id"):
            db.increment_topic_progress(
                user_id=user_id,
                topic_id=int(task["topic_id"]),
                completion_delta=15.0,
                revision_delta=1,
            )
    return get_student_predictions(user_id)


def render_planner_page(user_id: int) -> None:
    """Render the Smart Daily Study Planner page."""
    st.title("🗓️ Smart Study Planner")
    st.caption(
        "Calm, realistic daily study blocks prioritized around your weak subjects, uploaded books/slides, and exam dates — "
        "designed to help you prepare steadily without stress."
    )

    subjects = db.get_subjects(user_id)
    if not subjects:
        render_empty_state(
            "No Subjects Found for Planning",
            "Create your custom subjects and topics first so the Smart Planner can schedule targeted study blocks.",
            "🗓️",
        )
        return

    user = db.get_user_by_id(user_id) or {}
    default_goal = float(user.get("daily_study_goal_hrs", 4.0))

    c1, c2, c3 = st.columns([1.2, 1.2, 1])
    plan_date = c1.date_input("Plan Date", value=date.today())
    plan_date_str = plan_date.strftime("%Y-%m-%d")
    avail_hours = c2.slider("Available Study Time (hours)", 0.5, 12.0, default_goal, 0.5)
    c3.markdown("<div style='height:1.75rem;'></div>", unsafe_allow_html=True)
    if c3.button("✨ Generate Smart Plan", type="primary", use_container_width=True):
        generate_daily_plan(user_id, available_hours=avail_hours, plan_date=plan_date_str)
        st.success("Personalized daily study plan generated!")
        st.rerun()

    tasks = db.get_study_plan(user_id, plan_date_str)
    if not tasks:
        render_empty_state(
            "No Study Plan for This Date Yet",
            "Click 'Generate Smart Plan' above to create an AI-prioritized schedule tailored to your exam dates and weak areas.",
            "✨",
        )
        return

    done_count = sum(1 for t in tasks if t["is_completed"])
    total_mins = sum(int(t["recommended_minutes"]) for t in tasks)
    st.progress(done_count / len(tasks), text=f"Plan Progress: {done_count}/{len(tasks)} tasks completed ({total_mins} min scheduled)")

    activity_colors = {
        "Revise": "#6366F1",
        "Practice Questions": "#F59E0B",
        "Watch Lecture": "#06B6D4",
        "Solve Past Paper": "#EC4899",
        "Take Quiz": "#10B981",
    }

    for task in tasks:
        tid = task["id"]
        checked = bool(task["is_completed"])
        col_chk, col_card = st.columns([0.5, 9.5])
        new_val = col_chk.checkbox(
            "Done",
            value=checked,
            key=f"plan_chk_{tid}",
            label_visibility="collapsed",
        )
        if new_val != checked:
            updated_pred = complete_plan_task(user_id, tid, new_val)
            if new_val:
                st.toast(
                    f"Task completed! Updated overall predicted score: {updated_pred['overall_predicted']:.1f}%",
                    icon="📈",
                )
            st.rerun()

        act = task["activity"]
        act_col = activity_colors.get(act, "#6366F1")
        topic_lbl = task["topic_name"] or "General Review"
        strike = "text-decoration:line-through; opacity:0.65;" if checked else ""
        col_card.markdown(
            f"""
            <div class="sm-card" style="border-left:4px solid {task.get('subject_color', '#6366F1')}; {strike}">
                <div style="display:flex; justify-content:space-between; flex-wrap:wrap; gap:0.5rem; align-items:center;">
                    <div>
                        <b>{task['subject_name']}</b> — {topic_lbl}
                        &nbsp;{render_badge(act, act_col)}
                    </div>
                    <div style="font-size:0.9rem; font-weight:700;">
                        ⏱️ {task['recommended_minutes']} min
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Live ML Prediction Snapshot right below the planner
    st.divider()
    st.subheader("📈 Live AI Exam Readiness (Updates When Tasks Complete)")
    pred = get_student_predictions(user_id)
    pred_df = pred["subject_predictions"]
    if not pred_df.empty:
        cols = st.columns(min(4, len(pred_df)))
        for idx, (_, r) in enumerate(pred_df.iterrows()):
            with cols[idx % len(cols)]:
                st.metric(
                    label=r["subject_name"],
                    value=f"{r['predicted_score']:.1f}%",
                    delta=f"{r['risk_emoji']} {r['risk_level']}",
                )
