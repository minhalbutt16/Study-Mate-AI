"""Machine-learning exam score prediction & readiness engine for StudyMate AI.

Implements Linear Regression (baseline) and Random Forest Regressor (comparison)
across the 9 required student performance & preparation features.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import database as db
from subjects import get_subject_performance_summary
from utils import get_risk_level, plotly_theme, render_badge, render_empty_state, render_kpi_card

FEATURE_COLUMNS = [
    "study_hours_per_week",
    "avg_quiz_score",
    "assignment_completion",
    "topic_completion_pct",
    "revision_count",
    "days_remaining",
    "self_confidence",
    "subject_difficulty",
    "previous_exam_score",
]

FEATURE_LABELS = {
    "study_hours_per_week": "Study Hours / Week",
    "avg_quiz_score": "Average Quiz Score",
    "assignment_completion": "Assignment Completion",
    "topic_completion_pct": "Topic Completion %",
    "revision_count": "Revision Count",
    "days_remaining": "Days Before Exam",
    "self_confidence": "Self-Confidence (1-10)",
    "subject_difficulty": "Subject Difficulty",
    "previous_exam_score": "Previous Exam Score",
}

DIFFICULTY_TO_NUM = {"Easy": 1.0, "Medium": 2.0, "Hard": 3.0}


@dataclass
class PredictionBundle:
    lr_model: Pipeline
    rf_model: RandomForestRegressor
    metrics: dict[str, dict[str, float]]
    feature_importances: pd.DataFrame


@lru_cache(maxsize=1)
def _generate_calibrated_dataset(n_samples: int = 600, seed: int = 42) -> pd.DataFrame:
    """Generate realistic calibrated educational records for cold-start & baseline training."""
    rng = np.random.default_rng(seed)
    study_hours = rng.uniform(0.5, 18.0, n_samples)
    avg_quiz = np.clip(rng.normal(66, 17, n_samples), 20, 100)
    assignment = np.clip(avg_quiz + rng.normal(6, 10, n_samples), 25, 100)
    topic_pct = np.clip(study_hours * 4.2 + rng.normal(22, 16, n_samples), 5, 100)
    revisions = np.clip(np.round(topic_pct / 22.0 + rng.normal(0.5, 1.2, n_samples)), 0, 12)
    days_rem = rng.integers(1, 60, n_samples).astype(float)
    confidence = np.clip(np.round(avg_quiz / 12.0 + rng.normal(0.8, 1.3, n_samples)), 1, 10)
    difficulty = rng.choice([1.0, 2.0, 3.0], size=n_samples, p=[0.25, 0.45, 0.30])
    prev_exam = np.clip(avg_quiz + rng.normal(-2, 11, n_samples), 20, 100)

    # Ground-truth educational signal with realistic non-linear diminishing returns
    expected = (
        0.28 * avg_quiz
        + 0.22 * prev_exam
        + 0.14 * assignment
        + 0.16 * topic_pct
        + 1.35 * np.minimum(study_hours, 14.0)
        + 1.65 * np.minimum(revisions, 6.0)
        + 1.10 * confidence
        + 0.08 * np.minimum(days_rem, 30.0)
        - 3.4 * (difficulty - 1.0)
        - 4.5
        + rng.normal(0, 3.2, n_samples)
    )
    expected = np.clip(expected, 15.0, 99.5)

    return pd.DataFrame(
        {
            "study_hours_per_week": study_hours,
            "avg_quiz_score": avg_quiz,
            "assignment_completion": assignment,
            "topic_completion_pct": topic_pct,
            "revision_count": revisions,
            "days_remaining": days_rem,
            "self_confidence": confidence,
            "subject_difficulty": difficulty,
            "previous_exam_score": prev_exam,
            "target_score": expected,
        }
    )


@lru_cache(maxsize=32)
def _fit_models_cached(personal_key: tuple[tuple[float, ...], ...]) -> PredictionBundle:
    """Fit and cache Linear Regression and Random Forest models by personal record signature."""
    df = _generate_calibrated_dataset().copy()
    if personal_key:
        cols = FEATURE_COLUMNS + ["target_score"]
        personal_rows = [dict(zip(cols, row)) for row in personal_key]
        personal_df = pd.DataFrame(personal_rows * 4)
        df = pd.concat([df, personal_df], ignore_index=True)

    X = df[FEATURE_COLUMNS]
    y = df["target_score"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    lr_model = Pipeline([("scaler", StandardScaler()), ("lr", LinearRegression())])
    lr_model.fit(X_train, y_train)
    lr_pred = np.clip(lr_model.predict(X_test), 0, 100)

    rf_model = RandomForestRegressor(n_estimators=80, max_depth=9, random_state=42)
    rf_model.fit(X_train, y_train)
    rf_pred = np.clip(rf_model.predict(X_test), 0, 100)

    metrics = {
        "Linear Regression": {
            "MAE": round(float(mean_absolute_error(y_test, lr_pred)), 2),
            "RMSE": round(float(root_mean_squared_error(y_test, lr_pred)), 2),
            "R2": round(float(r2_score(y_test, lr_pred)), 3),
        },
        "Random Forest": {
            "MAE": round(float(mean_absolute_error(y_test, rf_pred)), 2),
            "RMSE": round(float(root_mean_squared_error(y_test, rf_pred)), 2),
            "R2": round(float(r2_score(y_test, rf_pred)), 3),
        },
    }

    lr_model.fit(X, y)
    rf_model.fit(X, y)

    imp_df = pd.DataFrame(
        {
            "Feature": [FEATURE_LABELS[f] for f in FEATURE_COLUMNS],
            "Importance": rf_model.feature_importances_,
        }
    ).sort_values("Importance", ascending=True)

    return PredictionBundle(
        lr_model=lr_model,
        rf_model=rf_model,
        metrics=metrics,
        feature_importances=imp_df,
    )


def train_prediction_models(user_id: int | None = None) -> PredictionBundle:
    """Train Linear Regression and Random Forest Regressor models.

    When user_id is supplied and the student has subjects with logged assessments,
    their personal historical performance records are appended with light weighting
    so predictions personalize to the student's own patterns.
    """
    personal_rows: list[tuple[float, ...]] = []
    if user_id is not None:
        summary_df = get_subject_performance_summary(user_id)
        if not summary_df.empty:
            marked = summary_df[summary_df["has_marks"]]
            for _, r in marked.iterrows():
                personal_rows.append(
                    (
                        round(float(r["weekly_study_hours"]), 2),
                        round(float(r["avg_quiz_score"]), 2),
                        round(float(r["assignment_completion"]), 2),
                        round(float(r["topic_completion_pct"]), 2),
                        float(r["revision_count"]),
                        float(max(1, r["days_remaining"])),
                        round(float(r["self_confidence"]), 2),
                        DIFFICULTY_TO_NUM.get(str(r["difficulty"]), 2.0),
                        round(float(r["previous_exam_score"]), 2),
                        round(float(r["overall_avg"]), 2),
                    )
                )
    return _fit_models_cached(tuple(personal_rows))


def predict_single_subject(bundle: PredictionBundle, features: dict[str, float]) -> dict[str, Any]:
    """Run both Linear Regression and Random Forest predictions for one feature vector."""
    row_df = pd.DataFrame([[float(features[col]) for col in FEATURE_COLUMNS]], columns=FEATURE_COLUMNS)
    lr_score = float(np.clip(bundle.lr_model.predict(row_df)[0], 0.0, 100.0))
    rf_score = float(np.clip(bundle.rf_model.predict(row_df)[0], 0.0, 100.0))
    # Ensemble balance favoring Random Forest while preserving Linear Regression baseline visibility
    blended_score = round(0.45 * lr_score + 0.55 * rf_score, 1)

    readiness = round(
        float(
            np.clip(
                0.60 * blended_score
                + 0.25 * float(features["topic_completion_pct"])
                + 0.15 * min(100.0, float(features["revision_count"]) * 18.0),
                0.0,
                100.0,
            )
        ),
        1,
    )
    risk_label, risk_color, risk_emoji = get_risk_level(blended_score)
    return {
        "lr_predicted": round(lr_score, 1),
        "rf_predicted": round(rf_score, 1),
        "predicted_score": blended_score,
        "readiness_pct": readiness,
        "risk_level": risk_label,
        "risk_color": risk_color,
        "risk_emoji": risk_emoji,
    }


def _recommended_extra_hours(row: dict[str, Any], pred_score: float) -> tuple[float, str]:
    """Generate personalized study-time recommendation for a subject."""
    target = float(row["target_marks"])
    gap = max(0.0, target - pred_score)
    days_rem = max(1, int(row["days_remaining"]))
    if pred_score >= 75.0 and gap <= 2.0:
        hrs = max(2.0, round(float(row["weekly_study_hours"]), 1))
        return hrs, "On track — maintain steady revision and practice past papers."

    extra = min(8.0, round(1.5 + gap * 0.18 + (2.0 if days_rem <= 10 else 0.0), 1))
    rec_weekly = round(float(row["weekly_study_hours"]) + extra, 1)
    daily_mins = int(round((rec_weekly / 7.0) * 60 / 5.0) * 5)
    msg = (
        f"Increase to ~{rec_weekly:.1f} hrs/week (+{extra:.1f} hrs, ~{daily_mins} min/day) "
        f"with focus on unfinished topics & active recall."
    )
    return rec_weekly, msg


def get_student_predictions(user_id: int) -> dict[str, Any]:
    """Compute full ML predictions, weak subjects, weak topics, and study recommendations."""
    summary_df = get_subject_performance_summary(user_id)
    bundle = train_prediction_models(user_id)
    topics = db.get_topics(user_id)

    if summary_df.empty:
        return {
            "bundle": bundle,
            "subject_predictions": pd.DataFrame(),
            "weak_subjects": pd.DataFrame(),
            "weak_topics": pd.DataFrame(),
            "overall_predicted": 0.0,
            "overall_readiness": 0.0,
            "overall_risk": get_risk_level(0.0),
        }

    pred_rows: list[dict[str, Any]] = []
    for _, row in summary_df.iterrows():
        has_marks = bool(row["has_marks"])
        features = {
            "study_hours_per_week": float(row["weekly_study_hours"]),
            "avg_quiz_score": float(row["avg_quiz_score"]) if has_marks else 55.0,
            "assignment_completion": float(row["assignment_completion"]) if has_marks else 55.0,
            "topic_completion_pct": float(row["topic_completion_pct"]),
            "revision_count": float(row["revision_count"]),
            "days_remaining": float(max(0, int(row["days_remaining"]))),
            "self_confidence": float(row["self_confidence"]),
            "subject_difficulty": DIFFICULTY_TO_NUM.get(str(row["difficulty"]), 2.0),
            "previous_exam_score": float(row["previous_exam_score"]) if has_marks else 55.0,
        }
        res = predict_single_subject(bundle, features)
        rec_hrs, rec_msg = _recommended_extra_hours(row.to_dict(), res["predicted_score"])

        pred_rows.append(
            {
                **row.to_dict(),
                **res,
                "recommended_weekly_hours": rec_hrs,
                "recommendation": rec_msg,
                "data_quality": "Calibrated" if has_marks else "Estimated (add marks)",
            }
        )

    pred_df = pd.DataFrame(pred_rows)
    weak_subjects = pred_df[
        (pred_df["predicted_score"] < 75.0) | (pred_df["predicted_score"] < pred_df["target_marks"] - 5.0)
    ].sort_values("predicted_score", ascending=True)

    weak_topics_list: list[dict[str, Any]] = []
    pred_lookup = pred_df.set_index("subject_id").to_dict(orient="index")
    for t in topics:
        sub_info = pred_lookup.get(t["subject_id"], {})
        comp = float(t["completion_pct"])
        diff_w = DIFFICULTY_TO_NUM.get(t["difficulty"], 2.0)
        if comp < 70.0 or t["status"] in ("Not Started", "Learning"):
            urgency = (100.0 - comp) * 0.6 + diff_w * 12.0 - min(30, int(sub_info.get("days_remaining", 30))) * 0.5
            weak_topics_list.append(
                {
                    "topic_id": t["id"],
                    "subject_id": t["subject_id"],
                    "subject_name": t["subject_name"],
                    "topic_name": t["name"],
                    "difficulty": t["difficulty"],
                    "status": t["status"],
                    "completion_pct": comp,
                    "revision_count": int(t["revision_count"]),
                    "urgency_score": round(urgency, 1),
                    "suggested_minutes": 45 if comp < 40.0 else 30,
                }
            )
    weak_topics_df = (
        pd.DataFrame(weak_topics_list).sort_values("urgency_score", ascending=False)
        if weak_topics_list
        else pd.DataFrame()
    )

    overall_pred = round(float(pred_df["predicted_score"].mean()), 1)
    overall_ready = round(float(pred_df["readiness_pct"].mean()), 1)
    return {
        "bundle": bundle,
        "subject_predictions": pred_df,
        "weak_subjects": weak_subjects,
        "weak_topics": weak_topics_df,
        "overall_predicted": overall_pred,
        "overall_readiness": overall_ready,
        "overall_risk": get_risk_level(overall_pred),
    }


def render_prediction_page(user_id: int, theme_mode: str = "Dark") -> None:
    """Render the AI Exam Score Predictor & Model Comparison page."""
    st.title("🤖 AI Exam Score & Readiness Predictor")
    st.caption("Compares Linear Regression (baseline) and Random Forest Regressor across 9 personalized study features.")

    results = get_student_predictions(user_id)
    pred_df = results["subject_predictions"]
    bundle: PredictionBundle = results["bundle"]

    if pred_df.empty:
        render_empty_state(
            "No Subjects to Predict Yet",
            "Add your custom subjects, topics, and quiz marks first so the ML models can calculate your exam readiness.",
            "🤖",
        )
        return

    risk_lbl, risk_col, risk_ico = results["overall_risk"]
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Overall Predicted Score", f"{results['overall_predicted']:.1f}%", "Ensemble (LR + RF)", "#6366F1")
    with k2:
        render_kpi_card("Exam Readiness", f"{results['overall_readiness']:.1f}%", "Score + syllabus + revisions", "#10B981")
    with k3:
        render_kpi_card("Overall Risk Level", f"{risk_ico} {risk_lbl}", "Safe ≥75 | Warn 60-74 | High <60", risk_col)
    with k4:
        render_kpi_card("Weak Subjects", str(len(results["weak_subjects"])), f"{len(results['weak_topics'])} weak topics flagged", "#EF4444")

    st.subheader("Subject-Wise Predictions & Study Recommendations")
    for _, r in pred_df.iterrows():
        st.markdown(
            f"""
            <div class="sm-card" style="border-left: 5px solid {r['risk_color']};">
                <div style="display:flex; justify-content:space-between; flex-wrap:wrap; gap:0.5rem; align-items:center;">
                    <div>
                        <span style="font-size:1.1rem; font-weight:800;">{r['subject_name']}</span>
                        &nbsp;{render_badge(f"{r['risk_emoji']} {r['risk_level']}", r['risk_color'])}
                        &nbsp;{render_badge(r['data_quality'], '#64748B')}
                    </div>
                    <div style="font-size:0.95rem;">
                        Predicted: <b>{r['predicted_score']:.1f}%</b> &nbsp;|&nbsp;
                        Target: <b>{r['target_marks']:.0f}%</b> &nbsp;|&nbsp;
                        Readiness: <b>{r['readiness_pct']:.1f}%</b>
                    </div>
                </div>
                <div style="margin-top:0.45rem; font-size:0.86rem; color:var(--sm-muted);">
                    Linear Regression: <b>{r['lr_predicted']:.1f}%</b> &nbsp;|&nbsp;
                    Random Forest: <b>{r['rf_predicted']:.1f}%</b> &nbsp;|&nbsp;
                    Study/week: <b>{r['weekly_study_hours']:.1f}h</b> &nbsp;|&nbsp;
                    Days left: <b>{int(r['days_remaining'])}</b>
                </div>
                <div style="margin-top:0.45rem; font-size:0.9rem;">💡 <b>AI Advice:</b> {r['recommendation']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    pt = plotly_theme(theme_mode)
    col_c1, col_c2 = st.columns(2)
    with col_c1:
        st.subheader("Linear Regression vs Random Forest")
        fig_cmp = go.Figure()
        fig_cmp.add_bar(name="Linear Regression", x=pred_df["subject_name"], y=pred_df["lr_predicted"], marker_color="#6366F1")
        fig_cmp.add_bar(name="Random Forest", x=pred_df["subject_name"], y=pred_df["rf_predicted"], marker_color="#10B981")
        fig_cmp.add_scatter(name="Target Marks", x=pred_df["subject_name"], y=pred_df["target_marks"], mode="lines+markers", line=dict(color="#F59E0B", width=3))
        fig_cmp.update_layout(
            barmode="group",
            template=pt["template"],
            paper_bgcolor=pt["paper_bgcolor"],
            plot_bgcolor=pt["plot_bgcolor"],
            yaxis=dict(range=[0, 105], title="Score (%)"),
            margin=dict(t=20, b=20, l=10, r=10),
            legend=dict(orientation="h", y=1.12),
        )
        st.plotly_chart(fig_cmp, use_container_width=True)

    with col_c2:
        st.subheader("Random Forest Feature Importance")
        fig_imp = px.bar(
            bundle.feature_importances,
            x="Importance",
            y="Feature",
            orientation="h",
            color="Importance",
            color_continuous_scale="Viridis",
        )
        fig_imp.update_layout(
            template=pt["template"],
            paper_bgcolor=pt["paper_bgcolor"],
            plot_bgcolor=pt["plot_bgcolor"],
            coloraxis_showscale=False,
            margin=dict(t=20, b=20, l=10, r=10),
        )
        st.plotly_chart(fig_imp, use_container_width=True)

    st.subheader("Model Evaluation Metrics (Holdout Test Split)")
    m_df = pd.DataFrame.from_dict(bundle.metrics, orient="index").reset_index().rename(columns={"index": "Model"})
    st.dataframe(m_df, use_container_width=True, hide_index=True)

    if not results["weak_topics"].empty:
        st.subheader("Flagged Weak Topics (Priority Focus)")
        wt_show = results["weak_topics"][
            ["subject_name", "topic_name", "difficulty", "status", "completion_pct", "revision_count", "suggested_minutes"]
        ].rename(
            columns={
                "subject_name": "Subject",
                "topic_name": "Topic",
                "difficulty": "Difficulty",
                "status": "Status",
                "completion_pct": "Completion %",
                "revision_count": "Revisions",
                "suggested_minutes": "Recommended Min",
            }
        )
        st.dataframe(wt_show, use_container_width=True, hide_index=True)

    with st.expander("🎛️ Interactive What-If Score Simulator"):
        s1, s2, s3 = st.columns(3)
        sim_hrs = s1.slider("Study Hours / Week", 0.0, 25.0, 8.0, 0.5)
        sim_quiz = s2.slider("Avg Quiz Score (%)", 0.0, 100.0, 72.0, 1.0)
        sim_assign = s3.slider("Assignment Completion (%)", 0.0, 100.0, 80.0, 1.0)
        s4, s5, s6 = st.columns(3)
        sim_topic = s4.slider("Topic Completion (%)", 0.0, 100.0, 75.0, 5.0)
        sim_rev = s5.slider("Revision Count", 0, 12, 3)
        sim_days = s6.slider("Days Before Exam", 1, 60, 14)
        s7, s8, s9 = st.columns(3)
        sim_conf = s7.slider("Self-Confidence (1-10)", 1, 10, 7)
        sim_diff = s8.selectbox("Subject Difficulty", ["Easy", "Medium", "Hard"], index=1, key="sim_diff")
        sim_prev = s9.slider("Previous Exam Score (%)", 0.0, 100.0, 70.0, 1.0)

        sim_res = predict_single_subject(
            bundle,
            {
                "study_hours_per_week": sim_hrs,
                "avg_quiz_score": sim_quiz,
                "assignment_completion": sim_assign,
                "topic_completion_pct": sim_topic,
                "revision_count": float(sim_rev),
                "days_remaining": float(sim_days),
                "self_confidence": float(sim_conf),
                "subject_difficulty": DIFFICULTY_TO_NUM[sim_diff],
                "previous_exam_score": sim_prev,
            },
        )
        st.info(
            f"**Simulated Result:** {sim_res['risk_emoji']} **{sim_res['predicted_score']:.1f}%** ({sim_res['risk_level']}) "
            f"| Linear Regression: **{sim_res['lr_predicted']:.1f}%** | Random Forest: **{sim_res['rf_predicted']:.1f}%** "
            f"| Readiness: **{sim_res['readiness_pct']:.1f}%**"
        )
