"""Comprehensive automated test suite for StudyMate AI."""

from __future__ import annotations

from datetime import date, datetime, timedelta

import pytest

import ai_tutor
import analytics
import auth
import database as db
import documents
import planner
import prediction
import reminders
import subjects
import tracker
from utils import calculate_streak, get_risk_level


def _seed_sample_student(user_id: int) -> None:
    """Create sample subjects, topics, sessions, and marks for unit tests."""
    today = datetime.now()
    samples = [
        ("Algorithms", 14, 85.0, "Hard", "#6366F1", "Dynamic Programming", 35.0, 58.0),
        ("Database Systems", 21, 88.0, "Medium", "#10B981", "Normalization", 90.0, 86.0),
        ("Linear Algebra", 9, 80.0, "Hard", "#EC4899", "Eigenvalues", 40.0, 50.0),
    ]
    for name, days_ahead, target, diff, color, topic_name, comp, score in samples:
        sid = db.add_subject(user_id, name, (today + timedelta(days=days_ahead)).strftime("%Y-%m-%d"), target, diff, color)
        tid = db.add_topic(user_id, sid, topic_name, diff, "Learning", comp, 1, "Sample notes")
        db.add_performance_record(user_id, sid, "Quiz", f"{name} Quiz 1", score, 100.0, 90.0, 6)
        st_dt = (today - timedelta(days=1)).replace(hour=18, minute=0, second=0, microsecond=0)
        db.add_study_session(
            user_id, sid, tid, "Pomodoro", 3600, 300, 3900,
            st_dt.strftime("%Y-%m-%d %H:%M:%S"),
            (st_dt + timedelta(seconds=3900)).strftime("%Y-%m-%d %H:%M:%S"),
            st_dt.strftime("%Y-%m-%d"),
        )


@pytest.fixture(autouse=True)
def isolated_db(tmp_path, monkeypatch):
    """Point every test at an isolated temporary SQLite database."""
    db_file = tmp_path / "test_study.db"
    monkeypatch.setenv("STUDYMATE_DB_PATH", str(db_file))
    db.init_db()
    return db_file


def test_auth_and_zero_fixed_subjects():
    ok, _, user1 = auth.register_student("Alice", "alice@example.com", "secret123", 4.0)
    assert ok and user1 is not None

    # Duplicate email fails
    ok_dup, _, _ = auth.register_student("Alice Two", "alice@example.com", "secret123", 4.0)
    assert not ok_dup

    # Wrong password fails, right password succeeds
    ok_bad, _, _ = auth.authenticate_student("alice@example.com", "wrongpass")
    assert not ok_bad
    ok_good, _, logged = auth.authenticate_student("alice@example.com", "secret123")
    assert ok_good and logged["id"] == user1["id"]

    # Zero fixed subjects for new user
    assert db.get_subjects(user1["id"]) == []


def test_user_isolation_and_crud():
    _, _, u1 = auth.register_student("User One", "u1@example.com", "pass1234")
    _, _, u2 = auth.register_student("User Two", "u2@example.com", "pass1234")
    assert u1 and u2

    sid1 = db.add_subject(u1["id"], "Quantum Physics", (date.today() + timedelta(days=12)).strftime("%Y-%m-%d"), 88.0, "Hard")
    tid1 = db.add_topic(u1["id"], sid1, "Wave Functions", "Hard", "Learning", 40.0, 1, "Schrodinger equation")

    # User 2 cannot see User 1's subjects or topics
    assert db.get_subjects(u2["id"]) == []
    assert db.get_topics(u2["id"]) == []
    assert len(db.get_subjects(u1["id"])) == 1
    assert len(db.get_topics(u1["id"], sid1)) == 1

    # Update & delete topic
    db.update_topic(u1["id"], tid1, "Wave Functions", "Hard", "Practicing", 65.0, 2, "Updated notes")
    updated = db.get_topics(u1["id"], sid1)[0]
    assert updated["completion_pct"] == 65.0
    assert updated["status"] == "Practicing"


def test_study_tracker_and_streaks():
    _, _, u = auth.register_student("Sara", "sara@example.com", "pass1234")
    sid = db.add_subject(u["id"], "Calculus", (date.today() + timedelta(days=15)).strftime("%Y-%m-%d"), 85.0, "Medium")
    tid = db.add_topic(u["id"], sid, "Integrals", "Medium", "Learning", 50.0, 1, "")

    now = datetime.now().replace(hour=19, minute=0, second=0, microsecond=0)
    for d_off in range(3):
        st_dt = now - timedelta(days=d_off)
        en_dt = st_dt + timedelta(seconds=3600)
        db.add_study_session(
            u["id"], sid, tid, "Pomodoro", 3600, 300, 3900,
            st_dt.strftime("%Y-%m-%d %H:%M:%S"),
            en_dt.strftime("%Y-%m-%d %H:%M:%S"),
            st_dt.strftime("%Y-%m-%d"),
        )

    stats = tracker.compute_study_stats(u["id"])
    assert stats["today_seconds"] == 3600
    assert stats["week_seconds"] == 3 * 3600
    assert stats["current_streak"] == 3
    assert "Evening" in stats["productive_time"]

    cur, best = calculate_streak([date.today().strftime("%Y-%m-%d"), (date.today() - timedelta(days=1)).strftime("%Y-%m-%d")])
    assert cur == 2 and best == 2


def test_ml_prediction_and_risk_levels():
    assert get_risk_level(82.0)[0] == "Safe"
    assert get_risk_level(68.0)[0] == "Needs Improvement"
    assert get_risk_level(54.0)[0] == "High Risk"

    _, _, u = auth.register_student("Bilal", "bilal@example.com", "pass1234")
    _seed_sample_student(u["id"])

    res = prediction.get_student_predictions(u["id"])
    pred_df = res["subject_predictions"]
    assert len(pred_df) == 3
    assert set(res["bundle"].metrics.keys()) == {"Linear Regression", "Random Forest"}
    for _, r in pred_df.iterrows():
        assert 0.0 <= r["lr_predicted"] <= 100.0
        assert 0.0 <= r["rf_predicted"] <= 100.0
        assert 0.0 <= r["predicted_score"] <= 100.0
        assert r["risk_level"] in {"Safe", "Needs Improvement", "High Risk"}


def test_smart_planner_feedback_loop():
    _, _, u = auth.register_student("Zoya", "zoya@example.com", "pass1234")
    _seed_sample_student(u["id"])

    tasks = planner.generate_daily_plan(u["id"], available_hours=3.0)
    assert len(tasks) >= 2
    first_task = tasks[0]
    if first_task.get("topic_id"):
        before_topic = [t for t in db.get_topics(u["id"]) if t["id"] == first_task["topic_id"]][0]
        updated_pred = planner.complete_plan_task(u["id"], first_task["id"], True)
        after_topic = [t for t in db.get_topics(u["id"]) if t["id"] == first_task["topic_id"]][0]
        assert after_topic["completion_pct"] >= before_topic["completion_pct"]
        assert after_topic["revision_count"] == before_topic["revision_count"] + 1
        assert updated_pred["overall_predicted"] > 0


def test_ai_tutor_offline_fallback(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert ai_tutor.resolve_ai_provider("Auto") == ("none", "")

    _, _, u = auth.register_student("Omar", "omar@example.com", "pass1234")
    sid = db.add_subject(u["id"], "Biology", None, 80.0, "Medium")
    sub = db.get_subject(u["id"], sid)
    reply, used_live = ai_tutor.ask_claude_tutor(u["id"], "Give me MCQs on cell division", selected_subject=sub)
    assert used_live is False
    assert "Biology" in reply

    monkeypatch.setenv("GEMINI_API_KEY", "test-gem-key")
    assert ai_tutor.resolve_ai_provider("Auto") == ("gemini", "test-gem-key")
    from google import genai  # Verify google-genai SDK imports cleanly
    assert genai is not None


def test_reminders_and_exports():
    _, _, u = auth.register_student("Hina", "hina@example.com", "pass1234")
    _seed_sample_student(u["id"])
    added = reminders.generate_smart_reminders(u["id"])
    assert added >= 1

    preds = prediction.get_student_predictions(u["id"])
    stats = tracker.compute_study_stats(u["id"])
    csv_bytes = analytics.generate_progress_csv(preds["subject_predictions"])
    pdf_bytes = analytics.generate_progress_pdf(u, preds, stats)

    assert b"subject_name" in csv_bytes
    assert pdf_bytes.startswith(b"%PDF")

    db.clear_user_data(u["id"])
    assert db.get_subjects(u["id"]) == []


def test_legacy_flask_db_migration(tmp_path, monkeypatch):
    import sqlite3

    legacy_db = tmp_path / "legacy_study.db"
    conn = sqlite3.connect(str(legacy_db))
    conn.execute("CREATE TABLE subjects(name TEXT PRIMARY KEY, marks REAL)")
    conn.execute("CREATE TABLE sessions(id INTEGER PRIMARY KEY AUTOINCREMENT, subject TEXT, seconds REAL)")
    conn.commit()
    conn.close()

    monkeypatch.setenv("STUDYMATE_DB_PATH", str(legacy_db))
    db.init_db()
    _, _, u = auth.register_student("Legacy Tester", "legacy@example.com", "pass1234")
    assert db.get_subjects(u["id"]) == []


def test_ai_tutor_context_and_performance_summary():
    _, _, u = auth.register_student("Context Tester", "ctx@example.com", "pass1234")
    _seed_sample_student(u["id"])
    summary_df = subjects.get_subject_performance_summary(u["id"])
    assert len(summary_df) == 3

    subs = db.get_subjects(u["id"])
    topics = db.get_topics(u["id"], subs[0]["id"])
    ctx = ai_tutor.build_student_context(u["id"], subs[0], topics[0])
    assert subs[0]["name"] in ctx
    assert topics[0]["name"] in ctx
    assert "Weekly Study Hours:" in ctx


def test_document_extraction_for_pdf_docx_pptx_txt():
    import io
    from docx import Document
    from fpdf import FPDF
    from pptx import Presentation

    # 1. TXT
    txt, ext, warn = documents.extract_text_from_upload("notes.txt", b"Neural networks learn weights via backpropagation.")
    assert ext == "txt" and warn is None and "backpropagation" in txt

    # 2. PDF via fpdf2 -> pypdf
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=12)
    pdf.cell(180, 10, "Gradient descent minimizes loss functions iteratively.")
    pdf_bytes = bytes(pdf.output())
    pdf_txt, ext, warn = documents.extract_text_from_upload("chapter1.pdf", pdf_bytes)
    assert ext == "pdf" and warn is None and "Gradient descent" in pdf_txt

    # 3. DOCX
    doc = Document()
    doc.add_paragraph("Decision trees split features using information gain.")
    buf_docx = io.BytesIO()
    doc.save(buf_docx)
    docx_txt, ext, warn = documents.extract_text_from_upload("lecture.docx", buf_docx.getvalue())
    assert ext == "docx" and warn is None and "Decision trees" in docx_txt

    # 4. PPTX
    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = "Support Vector Machines"
    slide.placeholders[1].text = "Maximize margin between classes."
    buf_pptx = io.BytesIO()
    prs.save(buf_pptx)
    pptx_txt, ext, warn = documents.extract_text_from_upload("slides.pptx", buf_pptx.getvalue())
    assert ext == "pptx" and warn is None and "Support Vector Machines" in pptx_txt


def test_document_autoprep_quiz_and_prediction_loop(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    _, _, u = auth.register_student("Doc Student", "doc@example.com", "pass1234")
    sid = db.add_subject(u["id"], "Machine Learning", None, 85.0, "Medium")
    tid = db.add_topic(u["id"], sid, "Supervised Learning", "Medium", "Learning", 25.0, 0, "")

    sample_text = (
        "Supervised learning trains models on labeled examples consisting of input features and target labels. "
        "Linear regression predicts continuous numeric outputs, whereas logistic regression handles binary classification. "
        "Overfitting occurs when a model memorizes training noise and generalizes poorly to unseen validation data. "
        "Cross-validation and regularization help prevent overfitting."
    )
    prep_data = documents.analyze_document_and_generate_prep(
        "Machine Learning", "Supervised Learning", sample_text, num_mcqs=4, num_short=3, num_long=2
    )
    assert prep_data["calm_summary"]
    assert len(prep_data["mcqs"]) >= 2
    assert len(prep_data["short_questions"]) >= 2
    assert len(prep_data["long_questions"]) >= 1

    doc_id = db.add_study_document(
        u["id"], sid, "ml_notes.txt", "txt", sample_text,
        prep_data["calm_summary"], prep_data["key_concepts"], prep_data["difficulty_estimate"], topic_id=tid,
    )
    prep_id = db.save_prep_set(
        u["id"], sid, "ML Prep Pack", prep_data["mcqs"], prep_data["short_questions"], prep_data["long_questions"],
        document_id=doc_id, topic_id=tid,
    )
    prep_set = db.get_prep_sets(u["id"], document_id=doc_id)[0]
    assert prep_set["id"] == prep_id

    # Complete quiz with all correct answers -> updates performance_records & topic progress
    perfect_choices = [int(q["answer_index"]) for q in prep_set["mcqs"]]
    result = documents.complete_document_quiz(u["id"], prep_set, perfect_choices, log_to_performance=True)
    assert result["score_pct"] == 100.0
    assert len(db.get_performance_records(u["id"], sid)) == 1
    updated_topic = db.get_topics(u["id"], sid)[0]
    assert updated_topic["completion_pct"] > 25.0
    assert updated_topic["revision_count"] == 1

    # AI Tutor context picks up uploaded document summary
    sub = db.get_subject(u["id"], sid)
    ctx = ai_tutor.build_student_context(u["id"], sub, updated_topic)
    assert "ml_notes.txt" in ctx

