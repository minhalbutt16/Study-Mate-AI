"""Study Documents Hub (PDF, DOCX, PPTX, TXT) & Stress-Free Auto-Prep Generator."""

from __future__ import annotations

import io
import json
import os
import re
from typing import Any

import numpy as np
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer

import database as db
from ai_tutor import _gemini_model_candidates, resolve_ai_provider
from prediction import get_student_predictions
from utils import days_until, render_badge, render_empty_state, render_kpi_card


def extract_text_from_upload(filename: str, raw_bytes: bytes) -> tuple[str, str, str | None]:
    """Extract readable study text from PDF, DOCX, PPTX, TXT/MD, or legacy files.

    Returns (extracted_text, file_ext, optional_warning).
    """
    ext = os.path.splitext(filename)[1].lower().lstrip(".") or "txt"
    if not raw_bytes:
        return "", ext, "Uploaded file is empty."

    if ext == "pdf":
        try:
            from pypdf import PdfReader

            reader = PdfReader(io.BytesIO(raw_bytes))
            pages = [(page.extract_text() or "").strip() for page in reader.pages]
            text = "\n\n".join(p for p in pages if p)
            if not text.strip():
                return "", ext, "This PDF appears to be scanned images without selectable text. Paste key text below or use a text-based PDF."
            return text.strip(), ext, None
        except Exception as exc:
            return "", ext, f"Could not read PDF ({exc})."

    if ext == "docx":
        try:
            from docx import Document

            doc = Document(io.BytesIO(raw_bytes))
            parts: list[str] = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
            for table in doc.tables:
                for row in table.rows:
                    cells = [c.text.strip() for c in row.cells if c.text.strip()]
                    if cells:
                        parts.append(" | ".join(cells))
            text = "\n".join(parts).strip()
            if not text:
                return "", ext, "No text found inside this Word document."
            return text, ext, None
        except Exception as exc:
            return "", ext, f"Could not read DOCX ({exc})."

    if ext == "pptx":
        try:
            from pptx import Presentation

            prs = Presentation(io.BytesIO(raw_bytes))
            slides_text: list[str] = []
            for idx, slide in enumerate(prs.slides, start=1):
                slide_lines: list[str] = []
                for shape in slide.shapes:
                    if getattr(shape, "has_text_frame", False) and shape.text_frame:
                        txt = shape.text_frame.text.strip()
                        if txt:
                            slide_lines.append(txt)
                if getattr(slide, "has_notes_slide", False) and slide.notes_slide.notes_text_frame:
                    notes = slide.notes_slide.notes_text_frame.text.strip()
                    if notes:
                        slide_lines.append(f"Notes: {notes}")
                if slide_lines:
                    slides_text.append(f"Slide {idx}: " + "\n".join(slide_lines))
            text = "\n\n".join(slides_text).strip()
            if not text:
                return "", ext, "No text found inside this PowerPoint presentation."
            return text, ext, None
        except Exception as exc:
            return "", ext, f"Could not read PPTX ({exc})."

    if ext in ("txt", "md", "csv"):
        for enc in ("utf-8", "utf-16", "latin-1"):
            try:
                return raw_bytes.decode(enc).strip(), ext, None
            except UnicodeDecodeError:
                continue
        return raw_bytes.decode("utf-8", errors="ignore").strip(), ext, None

    if ext in ("doc", "ppt"):
        # Best-effort printable string recovery for legacy binary Office files
        recovered = " ".join(re.findall(r"[A-Za-z0-9][A-Za-z0-9 ,.;:()'\"\-/%]{6,}", raw_bytes.decode("latin-1", errors="ignore")))
        if len(recovered.split()) >= 20:
            return recovered.strip(), ext, (
                f"Legacy `.{ext}` format detected — extracted readable text. For best accuracy, save as `.docx`/`.pptx`/`.pdf`."
            )
        return "", ext, f"Legacy binary `.{ext}` files need to be saved as `.docx`, `.pptx`, or `.pdf` first."

    return "", ext, f"Unsupported file type `.{ext}`. Supported: PDF, DOCX, PPTX, TXT, MD."


def estimate_calm_study_pacing(word_count: int, days_remaining: int | None) -> str:
    """Return a gentle, stress-free study schedule estimate in 20-minute micro-blocks."""
    est_minutes = max(20, min(240, int(round((word_count / 120.0) * 10.0 / 10.0) * 10)))
    blocks = max(1, round(est_minutes / 20))
    if days_remaining is not None and days_remaining > 1:
        per_day = max(1, round(blocks / min(days_remaining, 5)))
        return f"{blocks} relaxed 20-min micro-sessions (~{est_minutes} min total) — just {per_day} session(s)/day, zero cramming!"
    return f"{blocks} calm 20-min micro-sessions (~{est_minutes} min total) with short 5-min breaks."


def _offline_analyze_document(
    subject_name: str,
    topic_name: str,
    extracted_text: str,
    num_mcqs: int = 5,
    num_short: int = 4,
    num_long: int = 2,
) -> dict[str, Any]:
    """Generate a calm summary, concepts, MCQs, short & long questions offline via TF-IDF."""
    sentences = [
        s.strip()
        for s in re.split(r"(?<=[.!?])\s+|\n+", extracted_text)
        if len(s.strip().split()) >= 5
    ]
    if not sentences:
        sentences = [f"{subject_name} ({topic_name}) core concepts and definitions."]

    top_sentences = sentences[:4]
    key_terms: list[str] = []
    try:
        vec = TfidfVectorizer(stop_words="english", max_features=8, ngram_range=(1, 2))
        mat = vec.fit_transform(sentences)
        scores = np.asarray(mat.sum(axis=0)).ravel()
        terms = vec.get_feature_names_out()
        ranked_idx = np.argsort(scores)[::-1]
        key_terms = [str(terms[i]).title() for i in ranked_idx[:6]]
    except Exception:
        words = [w.strip(".,:;()") for w in extracted_text.split() if len(w) > 5]
        key_terms = list(dict.fromkeys(w.title() for w in words))[:6]

    if not key_terms:
        key_terms = [topic_name if topic_name != "General Study" else subject_name]

    calm_summary = (
        f"Take it step by step — here is your relaxed overview of **{subject_name}**"
        f"{f' ({topic_name})' if topic_name else ''}:\n\n"
        + "\n".join(f"- {s}" for s in top_sentences[:4])
    )

    mcqs: list[dict[str, Any]] = []
    for i in range(min(num_mcqs, max(2, len(key_terms)))):
        concept = key_terms[i % len(key_terms)]
        sent = sentences[i % len(sentences)]
        distractors = [t for t in key_terms if t != concept][:3]
        while len(distractors) < 3:
            distractors.append(f"Unrelated Concept {len(distractors) + 1}")
        options = [concept] + distractors[:3]
        shift = i % 4
        ordered = options[-shift:] + options[:-shift]
        ans_idx = ordered.index(concept)
        mcqs.append(
            {
                "question": f"Which key concept from your notes directly relates to: \"{sent[:130]}...\"?",
                "options": ordered,
                "answer_index": ans_idx,
                "explanation": f"Your material highlights **{concept}** in this section.",
            }
        )

    short_questions = [
        {
            "question": f"In your own words, explain '{term}' in the context of {subject_name}.",
            "model_answer": sentences[idx % len(sentences)],
        }
        for idx, term in enumerate(key_terms[:num_short])
    ]

    long_questions = [
        {
            "question": f"Discuss the main ideas of {topic_name or subject_name}, including {', '.join(key_terms[:3])}, with examples.",
            "answer_outline": (
                "1. Introduce the core objective in simple terms.\n"
                + "\n".join(f"{j + 2}. Explain {t} and how it applies." for j, t in enumerate(key_terms[:3]))
                + "\n5. Conclude with a real-world or exam example."
            ),
        }
        for _ in range(min(num_long, 2))
    ]
    if len(long_questions) > 1:
        long_questions[1]["question"] = (
            f"Compare and contrast {key_terms[0]} and {key_terms[min(1, len(key_terms) - 1)]} from your {subject_name} material."
        )

    return {
        "calm_summary": calm_summary,
        "difficulty_estimate": "Hard" if len(extracted_text.split()) > 1500 else "Medium",
        "key_concepts": key_terms,
        "mcqs": mcqs,
        "short_questions": short_questions,
        "long_questions": long_questions,
        "used_ai": False,
    }


def _parse_json_payload(raw_text: str) -> dict[str, Any] | None:
    """Extract JSON object from an LLM response even if wrapped in code fences."""
    cleaned = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    else:
        brace_match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if brace_match:
            cleaned = brace_match.group(0)
    try:
        data = json.loads(cleaned)
        return data if isinstance(data, dict) else None
    except json.JSONDecodeError:
        return None


def analyze_document_and_generate_prep(
    subject_name: str,
    topic_name: str,
    extracted_text: str,
    num_mcqs: int = 5,
    num_short: int = 4,
    num_long: int = 2,
) -> dict[str, Any]:
    """Analyze uploaded study material and auto-generate summary, concepts, and exam prep."""
    provider, api_key = resolve_ai_provider("Auto")
    excerpt = extracted_text[:14000]

    if provider == "none" or not api_key:
        return _offline_analyze_document(subject_name, topic_name, excerpt, num_mcqs, num_short, num_long)

    prompt = (
        f"You are StudyMate AI, a calm, supportive university tutor whose goal is to help students learn "
        f"without stress or overwhelm.\n"
        f"Subject: {subject_name}\n"
        f"Topic: {topic_name or 'General'}\n\n"
        f"Analyze the student's uploaded study material below and return ONLY valid JSON matching this exact schema:\n"
        "{\n"
        '  "calm_summary": "A warm, encouraging, easy-to-read 5-minute summary with clear bullet takeaways.",\n'
        '  "difficulty_estimate": "Easy" | "Medium" | "Hard",\n'
        '  "key_concepts": ["Concept 1", "Concept 2", ... up to 6 concise topic names],\n'
        '  "mcqs": [\n'
        '    {"question": "...", "options": ["A", "B", "C", "D"], "answer_index": 0, "explanation": "Gentle 1-line explanation"}\n'
        f"  ] ({num_mcqs} items),\n"
        '  "short_questions": [\n'
        '    {"question": "...", "model_answer": "Clear 2-4 sentence exam answer"}\n'
        f"  ] ({num_short} items),\n"
        '  "long_questions": [\n'
        '    {"question": "...", "answer_outline": "Structured numbered exam answer outline"}\n'
        f"  ] ({num_long} items)\n"
        "}\n\n"
        f"STUDY MATERIAL:\n{excerpt}"
    )

    raw_response = ""
    try:
        if provider == "gemini":
            from google import genai

            client = genai.Client(api_key=api_key)
            for model_id in _gemini_model_candidates():
                try:
                    interaction = client.interactions.create(
                        model=model_id,
                        input=prompt,
                        generation_config={"max_output_tokens": 2400},
                    )
                    raw_response = (interaction.output_text or "").strip()
                    if raw_response:
                        break
                except Exception as exc:
                    err_txt = str(exc).lower()
                    if any(tok in err_txt for tok in ("503", "429", "unavailable", "high demand", "overloaded", "not_found")):
                        continue
                    raise
        elif provider == "claude":
            from anthropic import Anthropic

            client = Anthropic(api_key=api_key)
            model_name = os.getenv("CLAUDE_MODEL", "claude-sonnet-4-5").strip() or "claude-sonnet-4-5"
            resp = client.messages.create(
                model=model_name,
                max_tokens=2400,
                messages=[{"role": "user", "content": prompt}],
            )
            raw_response = "\n".join(b.text for b in resp.content if getattr(b, "type", "") == "text").strip()
    except Exception:
        raw_response = ""

    parsed = _parse_json_payload(raw_response) if raw_response else None
    if not parsed:
        return _offline_analyze_document(subject_name, topic_name, excerpt, num_mcqs, num_short, num_long)

    # Normalize & validate every field safely
    mcqs_clean: list[dict[str, Any]] = []
    for item in parsed.get("mcqs", [])[:num_mcqs]:
        opts = [str(o) for o in item.get("options", [])][:4]
        if len(opts) >= 2 and item.get("question"):
            ans_idx = int(item.get("answer_index", 0))
            ans_idx = max(0, min(len(opts) - 1, ans_idx))
            mcqs_clean.append(
                {
                    "question": str(item["question"]),
                    "options": opts,
                    "answer_index": ans_idx,
                    "explanation": str(item.get("explanation", "")),
                }
            )

    short_clean = [
        {"question": str(s["question"]), "model_answer": str(s.get("model_answer", ""))}
        for s in parsed.get("short_questions", [])[:num_short]
        if isinstance(s, dict) and s.get("question")
    ]
    long_clean = [
        {"question": str(lq["question"]), "answer_outline": str(lq.get("answer_outline", ""))}
        for lq in parsed.get("long_questions", [])[:num_long]
        if isinstance(lq, dict) and lq.get("question")
    ]

    if not mcqs_clean:
        return _offline_analyze_document(subject_name, topic_name, excerpt, num_mcqs, num_short, num_long)

    diff = str(parsed.get("difficulty_estimate", "Medium"))
    if diff not in ("Easy", "Medium", "Hard"):
        diff = "Medium"

    return {
        "calm_summary": str(parsed.get("calm_summary", "")).strip() or f"Summary for {subject_name}.",
        "difficulty_estimate": diff,
        "key_concepts": [str(c).strip() for c in parsed.get("key_concepts", []) if str(c).strip()][:6],
        "mcqs": mcqs_clean,
        "short_questions": short_clean,
        "long_questions": long_clean,
        "used_ai": True,
    }


def complete_document_quiz(
    user_id: int,
    prep_set: dict[str, Any],
    selected_answers: list[int],
    log_to_performance: bool = True,
) -> dict[str, Any]:
    """Grade an interactive MCQ quiz, record progress, and refresh ML predictions."""
    mcqs = prep_set.get("mcqs", [])
    total = max(1, len(mcqs))
    correct = 0
    feedback: list[dict[str, Any]] = []

    for idx, q in enumerate(mcqs):
        chosen = selected_answers[idx] if idx < len(selected_answers) else -1
        ans = int(q.get("answer_index", 0))
        is_right = chosen == ans
        if is_right:
            correct += 1
        feedback.append(
            {
                "question": q["question"],
                "chosen_idx": chosen,
                "correct_idx": ans,
                "options": q["options"],
                "is_correct": is_right,
                "explanation": q.get("explanation", ""),
            }
        )

    score_pct = round((correct / total) * 100.0, 1)
    db.record_prep_quiz_attempt(user_id, int(prep_set["id"]), score_pct)

    if log_to_performance:
        confidence_est = max(3, min(10, int(round(score_pct / 10.0))))
        db.add_performance_record(
            user_id=user_id,
            subject_id=int(prep_set["subject_id"]),
            record_type="Quiz",
            title=f"Auto-Prep: {prep_set['title'][:45]}",
            score=float(correct),
            max_score=float(total),
            attendance_pct=95.0,
            self_confidence=confidence_est,
        )
        if prep_set.get("topic_id"):
            db.increment_topic_progress(
                user_id=user_id,
                topic_id=int(prep_set["topic_id"]),
                completion_delta=15.0 if score_pct >= 60.0 else 8.0,
                revision_delta=1,
            )

    preds = get_student_predictions(user_id)
    return {
        "correct": correct,
        "total": total,
        "score_pct": score_pct,
        "feedback": feedback,
        "predictions": preds,
    }


def render_documents_page(user_id: int) -> None:
    """Render the Stress-Free Study Documents & Auto-Prep Center."""
    st.title("📄 Books, Slides & Stress-Free Auto-Prep")
    st.caption(
        "Upload your PDF books, Word notes, or PowerPoint slides — StudyMate AI gently summarizes them, "
        "creates practice MCQs, Short & Long Questions, and updates your exam predictions automatically."
    )

    subjects = db.get_subjects(user_id)
    if not subjects:
        render_empty_state(
            "Create a Subject First",
            "Add your custom subject in 'Subjects & Marks' (or load demo data), then upload your PDF, Word, or PPT slides here.",
            "📄",
        )
        return

    tab_upload, tab_library = st.tabs(["📤 Upload & Auto-Analyze", "📖 Calm Study Packs & Practice"])

    # ------------------------------------------------------------------
    # Tab 1: Upload & Auto-Analyze
    # ------------------------------------------------------------------
    with tab_upload:
        sub_map = {s["name"]: s for s in subjects}
        c1, c2 = st.columns(2)
        sel_sub_name = c1.selectbox("Select Subject", list(sub_map.keys()), key="doc_sub_sel")
        sel_sub = sub_map[sel_sub_name]

        topics = db.get_topics(user_id, sel_sub["id"])
        top_map: dict[str, dict[str, Any] | None] = {"Auto-detect / General Topic": None}
        for t in topics:
            top_map[t["name"]] = t
        sel_top_name = c2.selectbox("Related Topic (Optional)", list(top_map.keys()), key="doc_top_sel")
        sel_top = top_map[sel_top_name]

        uploaded = st.file_uploader(
            "Upload Book Chapter, Notes, or Lecture Slides",
            type=["pdf", "docx", "pptx", "txt", "md", "doc", "ppt"],
            help="Supported: PDF, DOCX, PPTX, TXT, MD. Large books are processed smoothly in calm sections.",
        )
        pasted_text = st.text_area(
            "Or Paste Syllabus / Book Text Directly (Optional)",
            height=130,
            placeholder="Paste notes, textbook excerpt, or lecture outline if you don't have a file handy...",
        )

        opt1, opt2, opt3, opt4 = st.columns([1, 1, 1, 1.5])
        n_mcqs = opt1.number_input("MCQs", 3, 12, 5, 1)
        n_short = opt2.number_input("Short Qs", 2, 8, 4, 1)
        n_long = opt3.number_input("Long Qs", 1, 5, 2, 1)
        auto_topics = opt4.checkbox("Auto-add detected concepts as topics", value=True)

        if st.button("✨ Analyze & Build Calm Study Pack", type="primary", use_container_width=True):
            extracted = ""
            file_ext = "txt"
            filename = f"{sel_sub_name}_Notes.txt"
            warn_msg = None

            if uploaded is not None:
                filename = uploaded.name
                extracted, file_ext, warn_msg = extract_text_from_upload(uploaded.name, uploaded.getvalue())
                if warn_msg:
                    st.warning(warn_msg)

            if pasted_text.strip():
                extracted = (extracted + "\n\n" + pasted_text.strip()).strip()
                if uploaded is None:
                    filename = f"{sel_top_name if sel_top else sel_sub_name}_Pasted_Notes.txt"

            if not extracted.strip():
                st.error("Please upload a readable PDF/DOCX/PPTX/TXT file or paste study text above.")
            else:
                with st.spinner("Reading your material calmly and creating your personalized prep pack..."):
                    analysis = analyze_document_and_generate_prep(
                        subject_name=sel_sub_name,
                        topic_name=sel_top_name if sel_top else "",
                        extracted_text=extracted,
                        num_mcqs=int(n_mcqs),
                        num_short=int(n_short),
                        num_long=int(n_long),
                    )
                    doc_id = db.add_study_document(
                        user_id=user_id,
                        subject_id=int(sel_sub["id"]),
                        topic_id=int(sel_top["id"]) if sel_top else None,
                        filename=filename,
                        file_type=file_ext,
                        extracted_text=extracted,
                        calm_summary=analysis["calm_summary"],
                        key_concepts=analysis["key_concepts"],
                        difficulty_estimate=analysis["difficulty_estimate"],
                    )
                    prep_title = f"{os.path.splitext(filename)[0]} Prep Pack"
                    db.save_prep_set(
                        user_id=user_id,
                        subject_id=int(sel_sub["id"]),
                        topic_id=int(sel_top["id"]) if sel_top else None,
                        document_id=doc_id,
                        title=prep_title,
                        mcqs=analysis["mcqs"],
                        short_questions=analysis["short_questions"],
                        long_questions=analysis["long_questions"],
                    )

                    added_topics = 0
                    if auto_topics and analysis["key_concepts"]:
                        existing_names = {t["name"].lower() for t in db.get_topics(user_id, int(sel_sub["id"]))}
                        for concept in analysis["key_concepts"][:4]:
                            if concept.lower() not in existing_names:
                                db.add_topic(
                                    user_id=user_id,
                                    subject_id=int(sel_sub["id"]),
                                    name=concept,
                                    difficulty=analysis["difficulty_estimate"],
                                    status="Learning",
                                    completion_pct=20.0,
                                    revision_count=0,
                                    notes=f"Auto-extracted from {filename}.\n\n{analysis['calm_summary'][:400]}",
                                )
                                added_topics += 1

                    mode_note = "AI-generated" if analysis["used_ai"] else "Generated with local analyzer"
                    st.success(
                        f"🌿 Done! ({mode_note}) Created calm summary, {len(analysis['mcqs'])} MCQs, "
                        f"{len(analysis['short_questions'])} Short Qs, and {len(analysis['long_questions'])} Long Qs"
                        + (f" (+{added_topics} topics added to {sel_sub_name})." if added_topics else ".")
                    )
                    st.info("Switch to the **📖 Calm Study Packs & Practice** tab to review and practice at your own pace!")

    # ------------------------------------------------------------------
    # Tab 2: Study Library & Interactive Practice
    # ------------------------------------------------------------------
    with tab_library:
        docs = db.get_study_documents(user_id)
        if not docs:
            render_empty_state(
                "No Study Documents Uploaded Yet",
                "Upload a PDF book, Word file, or PowerPoint lecture deck in the first tab — we'll handle the summarizing and question prep for you.",
                "📖",
            )
            return

        filter_subs = ["All Subjects"] + [s["name"] for s in subjects]
        chosen_filter = st.selectbox("Filter by Subject", filter_subs, key="doc_lib_filter")
        filtered_docs = [d for d in docs if chosen_filter == "All Subjects" or d["subject_name"] == chosen_filter]

        if not filtered_docs:
            st.info(f"No documents uploaded for {chosen_filter} yet.")
            return

        sub_lookup = {s["id"]: s for s in subjects}
        for doc in filtered_docs:
            did = int(doc["id"])
            sub_obj = sub_lookup.get(doc["subject_id"], {})
            rem_days = days_until(sub_obj.get("exam_date"))
            pacing = estimate_calm_study_pacing(int(doc["word_count"]), rem_days)
            diff_col = {"Easy": "#10B981", "Medium": "#F59E0B", "Hard": "#EF4444"}.get(doc["difficulty_estimate"], "#6366F1")

            st.markdown(
                f"""
                <div class="sm-card" style="border-left:5px solid {doc.get('subject_color', '#6366F1')};">
                    <div style="display:flex; justify-content:space-between; flex-wrap:wrap; gap:0.4rem; align-items:center;">
                        <div>
                            <span style="font-size:1.1rem; font-weight:800;">📄 {doc['filename']}</span>
                            &nbsp;{render_badge(doc['subject_name'], '#6366F1')}
                            &nbsp;{render_badge(doc['difficulty_estimate'], diff_col)}
                            &nbsp;{render_badge(doc['file_type'].upper(), '#06B6D4')}
                        </div>
                        <div style="font-size:0.85rem; color:var(--sm-muted);">
                            {doc['word_count']} words &nbsp;|&nbsp; Topic: <b>{doc.get('topic_name') or 'General'}</b>
                        </div>
                    </div>
                    <div style="margin-top:0.45rem; font-size:0.88rem; color:#10B981;">
                        🌿 <b>Stress-Free Pacing:</b> {pacing}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            with st.expander(f"📖 Open Calm Summary, Quiz, Short & Long Questions — {doc['filename']}", expanded=(len(filtered_docs) == 1)):
                st.markdown("#### 🌿 5-Minute Calm Summary")
                st.markdown(doc["calm_summary"] or "_No summary generated._")

                concepts = doc.get("key_concepts", [])
                if concepts:
                    st.markdown("**Key Concepts:** " + " · ".join(f"`{c}`" for c in concepts))

                prep_sets = db.get_prep_sets(user_id, document_id=did)
                if prep_sets:
                    prep = prep_sets[0]
                    pid = int(prep["id"])
                    t_mcq, t_short, t_long = st.tabs(
                        [
                            f"🎯 Practice Quiz ({len(prep['mcqs'])})",
                            f"✍️ Short Questions ({len(prep['short_questions'])})",
                            f"📝 Long Questions ({len(prep['long_questions'])})",
                        ]
                    )

                    with t_mcq:
                        if prep.get("last_quiz_score") is not None:
                            st.caption(
                                f"Last Practice Score: **{prep['last_quiz_score']:.1f}%** "
                                f"(Attempts: {prep['attempts_count']})"
                            )
                        mcqs = prep["mcqs"]
                        if not mcqs:
                            st.info("No MCQs in this pack.")
                        else:
                            with st.form(f"quiz_form_{pid}"):
                                user_choices: list[int] = []
                                for qi, q in enumerate(mcqs):
                                    st.markdown(f"**Q{qi + 1}. {q['question']}**")
                                    opts = q["options"]
                                    chosen_opt = st.radio(
                                        f"Answer Q{qi + 1}",
                                        options=list(range(len(opts))),
                                        format_func=lambda idx, o=opts: o[idx],
                                        key=f"q_{pid}_{qi}",
                                        label_visibility="collapsed",
                                    )
                                    user_choices.append(int(chosen_opt))

                                log_perf = st.checkbox(
                                    "Automatically update my Quiz Marks & AI Exam Prediction",
                                    value=True,
                                    key=f"log_p_{pid}",
                                )
                                if st.form_submit_button("✅ Check My Answers", type="primary", use_container_width=True):
                                    res = complete_document_quiz(user_id, prep, user_choices, log_to_performance=log_perf)
                                    st.session_state[f"quiz_result_{pid}"] = res
                                    st.rerun()

                            saved_res = st.session_state.get(f"quiz_result_{pid}")
                            if saved_res:
                                k1, k2 = st.columns(2)
                                with k1:
                                    render_kpi_card(
                                        "Calm Practice Result",
                                        f"{saved_res['correct']}/{saved_res['total']} ({saved_res['score_pct']:.1f}%)",
                                        "Great job practicing — every attempt strengthens recall!",
                                        "#10B981" if saved_res["score_pct"] >= 60 else "#F59E0B",
                                    )
                                with k2:
                                    preds = saved_res["predictions"]
                                    risk_lbl, risk_col, risk_ico = preds["overall_risk"]
                                    render_kpi_card(
                                        "Updated Exam Prediction",
                                        f"{preds['overall_predicted']:.1f}%",
                                        f"{risk_ico} {risk_lbl} (Readiness: {preds['overall_readiness']:.1f}%)",
                                        risk_col,
                                    )
                                for fi, fb in enumerate(saved_res["feedback"], start=1):
                                    icon = "✅" if fb["is_correct"] else "💡"
                                    ans_txt = fb["options"][fb["correct_idx"]]
                                    st.markdown(
                                        f"{icon} **Q{fi}:** Correct answer is **{ans_txt}**"
                                        + (f" — *{fb['explanation']}*" if fb["explanation"] else "")
                                    )

                    with t_short:
                        for si, sq in enumerate(prep["short_questions"], start=1):
                            st.markdown(f"**{si}. {sq['question']}**")
                            with st.expander("Reveal Calm Model Answer"):
                                st.write(sq["model_answer"])

                    with t_long:
                        for li, lq in enumerate(prep["long_questions"], start=1):
                            st.markdown(f"**{li}. {lq['question']}**")
                            with st.expander("Reveal Structured Answer Outline"):
                                st.markdown(lq["answer_outline"])

                del_col1, del_col2 = st.columns([4, 1])
                if del_col2.button("🗑️ Delete Doc", key=f"del_doc_{did}", use_container_width=True):
                    db.delete_study_document(user_id, did)
                    st.warning(f"Deleted '{doc['filename']}'.")
                    st.rerun()
