"""Interactive Plotly analytics dashboards and PDF/CSV progress report export."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from fpdf import FPDF
from fpdf.enums import XPos, YPos

import database as db
from prediction import get_student_predictions
from tracker import compute_study_stats
from utils import plotly_theme, render_empty_state, render_kpi_card


def _pdf_safe(text: str) -> str:
    """Sanitize text for standard core PDF fonts (Latin-1 safe)."""
    replacements = {
        "—": "-",
        "–": "-",
        "→": "->",
        "↑": "(up)",
        "↓": "(down)",
        "•": "-",
        "🟢": "[Safe]",
        "🟡": "[Needs Improvement]",
        "🔴": "[High Risk]",
    }
    out = str(text)
    for k, v in replacements.items():
        out = out.replace(k, v)
    return out.encode("latin-1", "ignore").decode("latin-1")


def generate_progress_pdf(user: dict[str, Any], pred_results: dict[str, Any], stats: dict[str, Any]) -> bytes:
    """Generate a clean downloadable PDF student progress report using fpdf2."""
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    # Header
    pdf.set_font("Helvetica", "B", 18)
    pdf.cell(pdf.epw, 10, _pdf_safe("StudyMate AI - Student Progress Report"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(
        pdf.epw,
        6,
        _pdf_safe(
            f"Student: {user.get('name', 'Student')} ({user.get('email', '')}) | "
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}"
        ),
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )
    pdf.ln(4)

    # Summary KPIs
    risk_lbl = pred_results["overall_risk"][0]
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(pdf.epw, 8, "Executive Summary", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 10)
    summary_lines = [
        f"Overall Predicted Exam Score: {pred_results['overall_predicted']:.1f}% ({risk_lbl})",
        f"Overall Exam Readiness: {pred_results['overall_readiness']:.1f}%",
        f"Total Focused Study Time: {stats['total_seconds'] / 3600.0:.2f} hrs (Weekly: {stats['week_seconds'] / 3600.0:.2f} hrs)",
        f"Current Study Streak: {stats['current_streak']} day(s) | Most Productive Window: {stats['productive_time']}",
    ]
    for line in summary_lines:
        pdf.cell(pdf.epw, 6, _pdf_safe(line), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(4)

    # Subject Breakdown
    pred_df = pred_results["subject_predictions"]
    if not pred_df.empty:
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(pdf.epw, 8, "Subject Predictions & Readiness", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.set_font("Helvetica", "B", 9)
        headers = [("Subject", 52), ("Study(h)", 20), ("Quiz%", 18), ("Done%", 18), ("Pred%", 18), ("Target%", 18), ("Risk", 46)]
        for h_txt, w in headers:
            pdf.cell(w, 7, h_txt, border=1)
        pdf.ln()

        pdf.set_font("Helvetica", "", 9)
        for _, r in pred_df.iterrows():
            pdf.cell(52, 7, _pdf_safe(str(r["subject_name"])[:24]), border=1)
            pdf.cell(20, 7, f"{r['total_study_hours']:.1f}", border=1)
            pdf.cell(18, 7, f"{r['avg_quiz_score']:.0f}%", border=1)
            pdf.cell(18, 7, f"{r['topic_completion_pct']:.0f}%", border=1)
            pdf.cell(18, 7, f"{r['predicted_score']:.1f}%", border=1)
            pdf.cell(18, 7, f"{r['target_marks']:.0f}%", border=1)
            pdf.cell(46, 7, _pdf_safe(str(r["risk_level"])), border=1)
            pdf.ln()
        pdf.ln(4)

        pdf.set_x(pdf.l_margin)
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(pdf.epw, 8, "AI Study Recommendations", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.set_font("Helvetica", "", 9)
        for _, r in pred_df.iterrows():
            pdf.set_x(pdf.l_margin)
            pdf.multi_cell(pdf.epw, 5.5, _pdf_safe(f"- {r['subject_name']}: {r['recommendation']}"))

    weak_topics = pred_results["weak_topics"]
    if not weak_topics.empty:
        pdf.ln(3)
        pdf.set_x(pdf.l_margin)
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(pdf.epw, 8, "Priority Weak Topics", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.set_font("Helvetica", "", 9)
        for _, wt in weak_topics.head(8).iterrows():
            pdf.set_x(pdf.l_margin)
            pdf.multi_cell(
                pdf.epw,
                5.5,
                _pdf_safe(
                    f"- {wt['subject_name']} -> {wt['topic_name']} "
                    f"({wt['completion_pct']:.0f}% complete, {wt['difficulty']})"
                ),
            )

    raw_out = pdf.output()
    return bytes(raw_out)


def generate_progress_csv(pred_df: pd.DataFrame) -> bytes:
    """Convert subject predictions & performance table into UTF-8 CSV bytes."""
    if pred_df.empty:
        return b""
    export_cols = [
        "subject_name",
        "difficulty",
        "exam_date",
        "days_remaining",
        "total_study_hours",
        "weekly_study_hours",
        "avg_quiz_score",
        "assignment_completion",
        "previous_exam_score",
        "topic_completion_pct",
        "revision_count",
        "lr_predicted",
        "rf_predicted",
        "predicted_score",
        "target_marks",
        "readiness_pct",
        "risk_level",
        "recommendation",
    ]
    available_cols = [c for c in export_cols if c in pred_df.columns]
    return pred_df[available_cols].to_csv(index=False).encode("utf-8")


def render_analytics_page(user: dict[str, Any], theme_mode: str = "Dark") -> None:
    """Render the interactive Analytics Dashboard & Report Exports."""
    user_id = int(user["id"])
    st.title("📊 Analytics & Progress Reports")
    st.caption("Explore study trends, quiz performance, predicted vs target marks, streak heatmaps, and downloadable reports.")

    subjects = db.get_subjects(user_id)
    if not subjects:
        render_empty_state(
            "No Analytics Data Available Yet",
            "Add your custom subjects, study sessions, and performance marks to unlock interactive analytics charts.",
            "📊",
        )
        return

    # Filters
    f1, f2 = st.columns([1.2, 1.8])
    default_start = date.today() - timedelta(days=30)
    date_range = f1.date_input("Date Range", value=(default_start, date.today()))
    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_d, end_d = date_range[0].strftime("%Y-%m-%d"), date_range[1].strftime("%Y-%m-%d")
    else:
        start_d, end_d = default_start.strftime("%Y-%m-%d"), date.today().strftime("%Y-%m-%d")

    all_sub_names = [s["name"] for s in subjects]
    chosen_subs = f2.multiselect("Filter Subjects", all_sub_names, default=all_sub_names)
    chosen_sids = {s["id"] for s in subjects if s["name"] in chosen_subs}

    sessions = [
        s for s in db.get_study_sessions(user_id, start_date=start_d, end_date=end_d)
        if s["subject_id"] in chosen_sids
    ]
    records = [
        r for r in db.get_performance_records(user_id)
        if r["subject_id"] in chosen_sids
    ]
    topics = [t for t in db.get_topics(user_id) if t["subject_id"] in chosen_sids]

    pred_results = get_student_predictions(user_id)
    pred_df = pred_results["subject_predictions"]
    if not pred_df.empty and chosen_sids:
        pred_df = pred_df[pred_df["subject_id"].isin(chosen_sids)]
    stats = compute_study_stats(user_id)

    # Export buttons
    e1, e2, _ = st.columns([1, 1, 2])
    csv_bytes = generate_progress_csv(pred_df)
    pdf_bytes = generate_progress_pdf(user, pred_results, stats)
    e1.download_button(
        "⬇️ Download CSV Report",
        data=csv_bytes,
        file_name=f"studymate_report_{date.today()}.csv",
        mime="text/csv",
        use_container_width=True,
        disabled=pred_df.empty,
    )
    e2.download_button(
        "📄 Download PDF Report",
        data=pdf_bytes,
        file_name=f"studymate_report_{date.today()}.pdf",
        mime="application/pdf",
        use_container_width=True,
    )

    pt = plotly_theme(theme_mode)
    k1, k2, k3, k4 = st.columns(4)
    filtered_hrs = sum(s["focused_seconds"] for s in sessions) / 3600.0
    avg_score = sum(r["percentage"] for r in records) / len(records) if records else 0.0
    avg_comp = sum(t["completion_pct"] for t in topics) / len(topics) if topics else 0.0
    with k1:
        render_kpi_card("Filtered Study Hours", f"{filtered_hrs:.1f} hrs", f"{start_d} to {end_d}", "#6366F1")
    with k2:
        render_kpi_card("Average Assessment", f"{avg_score:.1f}%", f"{len(records)} records", "#10B981")
    with k3:
        render_kpi_card("Topic Completion", f"{avg_comp:.1f}%", f"{len(topics)} topics", "#06B6D4")
    with k4:
        render_kpi_card("Study Streak", f"🔥 {stats['current_streak']}d", f"Best: {stats['best_streak']}d", "#F59E0B")

    # Row 1: Study Hours (Day / Week / Month) & Subject-wise Study Time
    r1_c1, r1_c2 = st.columns(2)
    with r1_c1:
        st.subheader("Study Hours (Day / Week / Month)")
        if sessions:
            s_df = pd.DataFrame(sessions)
            s_df["dt"] = pd.to_datetime(s_df["study_date"])
            s_df["hours"] = s_df["focused_seconds"] / 3600.0
            gran = st.radio("Aggregation", ["Daily", "Weekly", "Monthly"], horizontal=True, key="gran_radio")
            if gran == "Daily":
                agg = s_df.groupby(s_df["dt"].dt.strftime("%Y-%m-%d"), as_index=False)["hours"].sum().rename(columns={"dt": "Period"})
                agg.columns = ["Period", "Hours"]
            elif gran == "Weekly":
                agg = s_df.groupby(s_df["dt"].dt.to_period("W").astype(str), as_index=False)["hours"].sum()
                agg.columns = ["Period", "Hours"]
            else:
                agg = s_df.groupby(s_df["dt"].dt.to_period("M").astype(str), as_index=False)["hours"].sum()
                agg.columns = ["Period", "Hours"]
            fig1 = px.bar(agg, x="Period", y="Hours", color_discrete_sequence=["#6366F1"])
            fig1.update_layout(template=pt["template"], paper_bgcolor=pt["paper_bgcolor"], plot_bgcolor=pt["plot_bgcolor"], margin=dict(t=15, b=20))
            st.plotly_chart(fig1, use_container_width=True)
        else:
            st.info("No study sessions recorded in this filter range.")

    with r1_c2:
        st.subheader("Subject-Wise Study Time")
        if sessions:
            s_df = pd.DataFrame(sessions)
            sub_hrs = s_df.groupby("subject_name", as_index=False)["focused_seconds"].sum()
            sub_hrs["Hours"] = (sub_hrs["focused_seconds"] / 3600.0).round(2)
            fig2 = px.pie(sub_hrs, names="subject_name", values="Hours", hole=0.48)
            fig2.update_layout(template=pt["template"], paper_bgcolor=pt["paper_bgcolor"], margin=dict(t=15, b=20))
            st.plotly_chart(fig2, use_container_width=True)
        else:
            st.info("Log study sessions to view subject time distribution.")

    # Row 2: Quiz Performance Trend & Predicted vs Target Marks
    r2_c1, r2_c2 = st.columns(2)
    with r2_c1:
        st.subheader("Quiz & Assessment Performance Trend")
        if records:
            r_df = pd.DataFrame(records).sort_values("recorded_at")
            fig3 = px.line(
                r_df,
                x="recorded_at",
                y="percentage",
                color="subject_name",
                markers=True,
                hover_data=["title", "record_type"],
            )
            fig3.update_layout(
                template=pt["template"],
                paper_bgcolor=pt["paper_bgcolor"],
                plot_bgcolor=pt["plot_bgcolor"],
                yaxis=dict(range=[0, 105], title="Score %"),
                xaxis_title="Date",
                margin=dict(t=15, b=20),
            )
            st.plotly_chart(fig3, use_container_width=True)
        else:
            st.info("Add quiz or exam marks to plot performance trends.")

    with r2_c2:
        st.subheader("Predicted Marks vs Target Marks")
        if not pred_df.empty:
            fig4 = go.Figure()
            fig4.add_bar(name="Predicted %", x=pred_df["subject_name"], y=pred_df["predicted_score"], marker_color="#10B981")
            fig4.add_bar(name="Target %", x=pred_df["subject_name"], y=pred_df["target_marks"], marker_color="#6366F1")
            fig4.update_layout(
                barmode="group",
                template=pt["template"],
                paper_bgcolor=pt["paper_bgcolor"],
                plot_bgcolor=pt["plot_bgcolor"],
                yaxis=dict(range=[0, 105], title="Marks %"),
                margin=dict(t=15, b=20),
            )
            st.plotly_chart(fig4, use_container_width=True)

    # Row 3: Weak Subjects Chart & Topic Completion Chart
    r3_c1, r3_c2 = st.columns(2)
    with r3_c1:
        st.subheader("Subject Risk & Weakness Overview")
        if not pred_df.empty:
            sorted_p = pred_df.sort_values("predicted_score", ascending=True)
            fig5 = px.bar(
                sorted_p,
                x="predicted_score",
                y="subject_name",
                orientation="h",
                color="risk_level",
                color_discrete_map={"Safe": "#10B981", "Needs Improvement": "#F59E0B", "High Risk": "#EF4444"},
            )
            fig5.update_layout(
                template=pt["template"],
                paper_bgcolor=pt["paper_bgcolor"],
                plot_bgcolor=pt["plot_bgcolor"],
                xaxis=dict(range=[0, 105], title="Predicted Score %"),
                yaxis_title="",
                margin=dict(t=15, b=20),
            )
            st.plotly_chart(fig5, use_container_width=True)

    with r3_c2:
        st.subheader("Topic Completion Chart")
        if topics:
            t_df = pd.DataFrame(topics)
            fig6 = px.bar(
                t_df,
                x="completion_pct",
                y="name",
                color="subject_name",
                orientation="h",
                hover_data=["status", "difficulty"],
            )
            fig6.update_layout(
                template=pt["template"],
                paper_bgcolor=pt["paper_bgcolor"],
                plot_bgcolor=pt["plot_bgcolor"],
                xaxis=dict(range=[0, 105], title="Completion %"),
                yaxis_title="",
                margin=dict(t=15, b=20),
            )
            st.plotly_chart(fig6, use_container_width=True)
        else:
            st.info("Add chapters/topics to visualize topic completion.")

    # Row 4: Exam Countdown & Study Streak Calendar
    r4_c1, r4_c2 = st.columns(2)
    with r4_c1:
        st.subheader("Exam Countdown")
        if not pred_df.empty:
            ex_df = pred_df[pred_df["has_exam_date"]].sort_values("days_remaining")
            if not ex_df.empty:
                fig7 = px.bar(
                    ex_df,
                    x="days_remaining",
                    y="subject_name",
                    orientation="h",
                    color="days_remaining",
                    color_continuous_scale="RdYlGn",
                )
                fig7.update_layout(
                    template=pt["template"],
                    paper_bgcolor=pt["paper_bgcolor"],
                    plot_bgcolor=pt["plot_bgcolor"],
                    xaxis_title="Days Remaining",
                    yaxis_title="",
                    coloraxis_showscale=False,
                    margin=dict(t=15, b=20),
                )
                st.plotly_chart(fig7, use_container_width=True)
            else:
                st.info("Set exam dates on your subjects to see the exam countdown.")

    with r4_c2:
        st.subheader("Study Streak Calendar (Last 8 Weeks)")
        all_sessions = db.get_study_sessions(user_id)
        hours_by_day: dict[date, float] = {}
        for s in all_sessions:
            try:
                d_obj = datetime.strptime(s["study_date"][:10], "%Y-%m-%d").date()
                hours_by_day[d_obj] = hours_by_day.get(d_obj, 0.0) + s["focused_seconds"] / 3600.0
            except ValueError:
                continue

        end_day = date.today()
        start_day = end_day - timedelta(days=55)
        days_list = [start_day + timedelta(days=i) for i in range(56)]
        weekday_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        cal_rows = [
            {
                "Week": f"W{idx // 7 + 1}",
                "Weekday": weekday_names[d.weekday()],
                "Hours": round(hours_by_day.get(d, 0.0), 2),
                "Date": d.strftime("%Y-%m-%d"),
            }
            for idx, d in enumerate(days_list)
        ]
        cal_df = pd.DataFrame(cal_rows)
        pivot = cal_df.pivot(index="Weekday", columns="Week", values="Hours").reindex(weekday_names)
        fig8 = go.Figure(
            data=go.Heatmap(
                z=pivot.values,
                x=pivot.columns.tolist(),
                y=pivot.index.tolist(),
                colorscale="Greens",
                hoverongaps=False,
            )
        )
        fig8.update_layout(
            template=pt["template"],
            paper_bgcolor=pt["paper_bgcolor"],
            plot_bgcolor=pt["plot_bgcolor"],
            margin=dict(t=15, b=20),
        )
        st.plotly_chart(fig8, use_container_width=True)
