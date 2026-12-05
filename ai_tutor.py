"""Claude AI Tutor with personalized student context, Web Speech STT, and TTS."""

from __future__ import annotations

import io
import os
import re
from typing import Any, Iterator

import streamlit as st

import database as db
from prediction import get_student_predictions
from subjects import get_subject_performance_summary
from tracker import compute_study_stats
from utils import render_empty_state


def build_student_context(
    user_id: int,
    selected_subject: dict[str, Any] | None = None,
    selected_topic: dict[str, Any] | None = None,
) -> str:
    """Build rich, private academic context for Claude from the student's SQLite data."""
    user = db.get_user_by_id(user_id) or {}
    summary_df = get_subject_performance_summary(user_id)
    stats = compute_study_stats(user_id)
    preds = get_student_predictions(user_id)

    lines = [
        f"Student Name: {user.get('name', 'Student')}",
        f"Weekly Study Hours: {stats['week_seconds'] / 3600.0:.2f} hrs | Total Study Hours: {stats['total_seconds'] / 3600.0:.2f} hrs | Study Streak: {stats['current_streak']} days",
    ]

    if not preds["weak_subjects"].empty:
        weak_names = ", ".join(
            f"{r['subject_name']} (pred {r['predicted_score']:.0f}%)"
            for _, r in preds["weak_subjects"].iterrows()
        )
        lines.append(f"Weak Subjects: {weak_names}")
    else:
        lines.append("Weak Subjects: None currently flagged.")

    if not preds["weak_topics"].empty:
        weak_top_names = ", ".join(
            f"{r['subject_name']} -> {r['topic_name']} ({r['completion_pct']:.0f}%)"
            for _, r in preds["weak_topics"].head(5).iterrows()
        )
        lines.append(f"Weak / Incomplete Topics: {weak_top_names}")

    if selected_subject:
        sid = selected_subject["id"]
        sub_row = None
        if not summary_df.empty:
            match = summary_df[summary_df["subject_id"] == sid]
            if not match.empty:
                sub_row = match.iloc[0]
        lines.append("\n--- Active Subject Focus ---")
        lines.append(
            f"Subject: {selected_subject['name']} | Difficulty: {selected_subject['difficulty']} | "
            f"Target Marks: {selected_subject['target_marks']}% | Exam Date: {selected_subject.get('exam_date') or 'Not set'}"
        )
        if sub_row is not None:
            lines.append(
                f"Subject Study Hours: {sub_row['total_study_hours']:.2f}h (weekly: {sub_row['weekly_study_hours']:.2f}h) | "
                f"Quiz Avg: {sub_row['avg_quiz_score']:.1f}% | Prev Exam: {sub_row['previous_exam_score']:.1f}% | "
                f"Topic Completion: {sub_row['topic_completion_pct']:.1f}% | Days Until Exam: {sub_row['days_remaining']}"
            )

    if selected_topic:
        lines.append("\n--- Active Topic Focus ---")
        lines.append(
            f"Topic: {selected_topic['name']} | Difficulty: {selected_topic['difficulty']} | "
            f"Status: {selected_topic['status']} | Completion: {selected_topic['completion_pct']:.0f}% | "
            f"Revisions: {selected_topic['revision_count']}"
        )
        if selected_topic.get("notes"):
            lines.append(f"Student Notes / Syllabus:\n{selected_topic['notes'][:1500]}")

    return "\n".join(lines)


def _resolve_api_key() -> str:
    """Resolve ANTHROPIC_API_KEY from environment, st.secrets, or session override."""
    env_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    if env_key and env_key != "your_anthropic_api_key_here":
        return env_key
    try:
        secret_key = str(st.secrets.get("ANTHROPIC_API_KEY", "")).strip()
        if secret_key and secret_key != "your_anthropic_api_key_here":
            return secret_key
    except Exception:
        pass
    try:
        sess_key = str(st.session_state.get("session_anthropic_key", "")).strip()
        if sess_key:
            return sess_key
    except Exception:
        pass
    return ""


def _offline_fallback_reply(prompt: str, context: str, subject_name: str, topic_name: str) -> str:
    """Provide a helpful offline study-coach response when ANTHROPIC_API_KEY is missing/unreachable."""
    q = prompt.lower()
    target = f"{subject_name} ({topic_name})" if topic_name and topic_name != "All Topics" else subject_name
    if "mcq" in q or "quiz" in q:
        return (
            f"**[Offline Practice Mode — Set `ANTHROPIC_API_KEY` in `.env` for full Claude AI]**\n\n"
            f"Here is a quick active-recall framework for **{target}**:\n"
            "1. Define the core principle in one sentence without looking at notes.\n"
            "2. Identify the main formula, rule, or edge case most commonly tested.\n"
            "3. Write 2 compare/contrast examples and verify against your syllabus notes."
        )
    if "plan" in q or "revise" in q or "weak" in q:
        return (
            f"**[Offline Study Coach — Set `ANTHROPIC_API_KEY` in `.env` for live Claude tutoring]**\n\n"
            f"Based on your local records:\n```\n{context}\n```\n"
            f"**Recommended Next Steps for {target}:**\n"
            "- Run a 25-minute Pomodoro block on your lowest-completion topic.\n"
            "- Practice 5 exam-style questions without notes, then review mistakes.\n"
            "- Update your topic completion % and marks to refresh your ML prediction."
        )
    return (
        f"**[Offline Mode — `ANTHROPIC_API_KEY` is not configured or offline]**\n\n"
        f"I still loaded your academic context for **{target}**. Add your Anthropic API key in `.env` "
        f"(`ANTHROPIC_API_KEY=...`) and restart Streamlit to unlock full Claude explanations, custom MCQs, flashcards, and summaries."
    )


def ask_claude_tutor(
    user_id: int,
    question: str,
    selected_subject: dict[str, Any] | None = None,
    selected_topic: dict[str, Any] | None = None,
    chat_history: list[dict[str, Any]] | None = None,
) -> tuple[str, bool]:
    """Send a context-aware query to Claude via the official Anthropic Python SDK.

    Returns (reply_text, used_live_claude).
    """
    api_key = _resolve_api_key()
    model_name = os.getenv("CLAUDE_MODEL", "claude-sonnet-4-5").strip() or "claude-sonnet-4-5"
    context = build_student_context(user_id, selected_subject, selected_topic)
    sub_name = selected_subject["name"] if selected_subject else "General Studies"
    top_name = selected_topic["name"] if selected_topic else "All Topics"

    if not api_key:
        return _offline_fallback_reply(question, context, sub_name, top_name), False

    system_prompt = (
        "You are StudyMate AI, a warm, encouraging, and crystal-clear university study tutor.\n"
        "You must personalize every answer using the student's live academic profile below:\n\n"
        f"{context}\n\n"
        "Guidelines:\n"
        "- Explain concepts in simple, structured language with clear examples.\n"
        "- When asked for MCQs, provide options (A-D) followed by an Answer Key & brief explanations.\n"
        "- When asked for flashcards, format them cleanly as **Front** / **Back** pairs.\n"
        "- When giving study plans or revision advice, reference the student's actual weak areas, quiz scores, and exam dates.\n"
        "- Keep responses concise, scannable, and motivating."
    )

    messages: list[dict[str, str]] = []
    if chat_history:
        for turn in chat_history[-8:]:
            role = "assistant" if turn["role"] == "assistant" else "user"
            messages.append({"role": role, "content": turn["message"]})
    messages.append({"role": "user", "content": question})

    try:
        from anthropic import Anthropic

        client = Anthropic(api_key=api_key)
        response = client.messages.create(
            model=model_name,
            max_tokens=1400,
            system=system_prompt,
            messages=messages,
        )
        chunks = [
            block.text for block in response.content if getattr(block, "type", "") == "text"
        ]
        reply = "\n".join(chunks).strip()
        return reply or "I could not generate a response. Please try rephrasing your question.", True
    except Exception as exc:
        fallback = _offline_fallback_reply(question, context, sub_name, top_name)
        return f"⚠️ Claude API notice (`{type(exc).__name__}`): {exc}\n\n{fallback}", False


def stream_claude_tutor(
    user_id: int,
    question: str,
    selected_subject: dict[str, Any] | None = None,
    selected_topic: dict[str, Any] | None = None,
    chat_history: list[dict[str, Any]] | None = None,
) -> tuple[Iterator[str] | None, str | None]:
    """Stream text chunks from Claude when API key is configured; else return fallback text."""
    api_key = _resolve_api_key()
    model_name = os.getenv("CLAUDE_MODEL", "claude-sonnet-4-5").strip() or "claude-sonnet-4-5"
    context = build_student_context(user_id, selected_subject, selected_topic)
    sub_name = selected_subject["name"] if selected_subject else "General Studies"
    top_name = selected_topic["name"] if selected_topic else "All Topics"

    if not api_key:
        return None, _offline_fallback_reply(question, context, sub_name, top_name)

    system_prompt = (
        "You are StudyMate AI, a warm, encouraging, and crystal-clear university study tutor.\n"
        "Personalize every response using the student's live academic profile below:\n\n"
        f"{context}\n\n"
        "Guidelines:\n"
        "- Explain concepts simply with concrete examples.\n"
        "- Format MCQs with options A-D and a brief Answer Key.\n"
        "- Format flashcards cleanly as Q/A or Front/Back pairs.\n"
        "- Reference actual weak subjects, quiz marks, study hours, and exam countdowns when advising."
    )

    messages: list[dict[str, str]] = []
    if chat_history:
        for turn in chat_history[-8:]:
            role = "assistant" if turn["role"] == "assistant" else "user"
            messages.append({"role": role, "content": turn["message"]})
    messages.append({"role": "user", "content": question})

    def _gen() -> Iterator[str]:
        try:
            from anthropic import Anthropic

            client = Anthropic(api_key=api_key)
            with client.messages.stream(
                model=model_name,
                max_tokens=1400,
                system=system_prompt,
                messages=messages,
            ) as stream:
                for text in stream.text_stream:
                    yield text
        except Exception as exc:
            yield f"\n\n⚠️ Claude API error (`{type(exc).__name__}`): {exc}\n\n"
            yield _offline_fallback_reply(question, context, sub_name, top_name)

    return _gen(), None


# ---------------------------------------------------------------------------
# Browser Web Speech API (STT) & SpeechSynthesis (TTS) Components
# ---------------------------------------------------------------------------

_VOICE_MIC_COMPONENT = None


def _get_voice_mic_component():
    """Lazily register the bidirectional Web Speech API v2 component."""
    global _VOICE_MIC_COMPONENT
    if _VOICE_MIC_COMPONENT is None:
        _VOICE_MIC_COMPONENT = st.components.v2.component(
            "studymate_voice_mic",
            html="""
            <div class="voice-box">
                <button id="mic-btn" type="button">🎤 Tap to Speak</button>
                <span id="mic-status">Ready for voice input (Chrome / Edge / Mobile)</span>
            </div>
            """,
            css="""
            .voice-box {
                display: flex;
                align-items: center;
                gap: 0.75rem;
                flex-wrap: wrap;
                padding: 0.5rem 0.75rem;
                border-radius: 12px;
                border: 1px solid rgba(148,163,184,0.25);
                background: rgba(99,102,241,0.08);
                font-family: var(--st-font, system-ui, sans-serif);
            }
            #mic-btn {
                border: none;
                border-radius: 999px;
                padding: 0.5rem 1rem;
                font-weight: 700;
                font-size: 0.92rem;
                cursor: pointer;
                background: #6366F1;
                color: #FFFFFF;
                transition: transform 0.12s ease, background 0.15s ease;
            }
            #mic-btn.listening {
                background: #EF4444;
                transform: scale(1.03);
            }
            #mic-status {
                font-size: 0.86rem;
                color: var(--st-text-color, #94A3B8);
            }
            """,
            js="""
            export default function(component) {
                const { parentElement, setTriggerValue, data } = component;
                const btn = parentElement.querySelector("#mic-btn");
                const status = parentElement.querySelector("#mic-status");
                const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;

                if (!SpeechRec) {
                    btn.disabled = true;
                    btn.style.opacity = "0.55";
                    status.textContent = "Browser Web Speech API unavailable — use audio recorder fallback below.";
                    return;
                }

                let listening = false;
                let recognition = null;

                btn.onclick = () => {
                    if (listening && recognition) {
                        recognition.stop();
                        return;
                    }
                    recognition = new SpeechRec();
                    recognition.lang = data?.lang || "en-US";
                    recognition.interimResults = true;
                    recognition.maxAlternatives = 1;

                    recognition.onstart = () => {
                        listening = true;
                        btn.classList.add("listening");
                        btn.textContent = "⏹️ Listening... Tap to Stop";
                        status.textContent = "Speak your study question clearly...";
                    };

                    recognition.onresult = (event) => {
                        let transcript = "";
                        let isFinal = false;
                        for (let i = event.resultIndex; i < event.results.length; i++) {
                            transcript += event.results[i][0].transcript;
                            if (event.results[i].isFinal) isFinal = true;
                        }
                        status.textContent = transcript;
                        if (isFinal && transcript.trim()) {
                            setTriggerValue("speech", transcript.trim());
                        }
                    };

                    recognition.onerror = (event) => {
                        status.textContent = "Mic error: " + event.error;
                    };

                    recognition.onend = () => {
                        listening = false;
                        btn.classList.remove("listening");
                        btn.textContent = "🎤 Tap to Speak";
                    };

                    recognition.start();
                };

                return () => {
                    if (recognition && listening) {
                        try { recognition.stop(); } catch (e) {}
                    }
                };
            }
            """,
        )
    return _VOICE_MIC_COMPONENT


def _transcribe_audio_fallback(audio_file: Any, lang_code: str = "en-US") -> str:
    """Transcribe uploaded WAV audio from st.audio_input using SpeechRecognition."""
    try:
        import speech_recognition as sr

        recognizer = sr.Recognizer()
        raw_bytes = audio_file.getvalue()
        with sr.AudioFile(io.BytesIO(raw_bytes)) as source:
            audio_data = recognizer.record(source)
        return recognizer.recognize_google(audio_data, language=lang_code)
    except Exception as exc:
        st.warning(f"Audio transcription fallback could not decode speech: {exc}")
        return ""


def _speak_text_browser(text: str, lang_code: str = "en-US") -> None:
    """Read Claude's response aloud using browser window.speechSynthesis."""
    clean = re.sub(r"[`*_#>\[\]()]", " ", text)
    clean = re.sub(r"\s+", " ", clean).strip()[:1500]
    escaped = clean.replace("\\", "\\\\").replace("'", "\\'").replace("\n", " ")
    st.iframe(
        f"""
        <script>
        try {{
            if ("speechSynthesis" in window) {{
                window.speechSynthesis.cancel();
                const utter = new SpeechSynthesisUtterance('{escaped}');
                utter.lang = '{lang_code}';
                utter.rate = 1.0;
                window.speechSynthesis.speak(utter);
            }}
        }} catch (e) {{}}
        </script>
        """,
        height=1,
    )


def _on_voice_trigger() -> None:
    """Callback placeholder required by Streamlit v2 trigger components."""
    return None


def render_ai_tutor_page(user_id: int) -> None:
    """Render the Claude AI Tutor page with Speech-to-Text and Text-to-Speech."""
    st.title("🧠 Claude AI Study Tutor & Voice Assistant")
    st.caption("Ask questions by typing or speaking. Claude sees your active subject, topic notes, quiz marks, weak areas, and exam countdown.")

    api_key = _resolve_api_key()
    if not api_key:
        st.warning(
            "🔑 **Claude API Key Not Configured:** `ANTHROPIC_API_KEY` is currently missing in `.env`, "
            "so live Claude AI answers are disabled (running in Offline Fallback mode). "
            "Add `ANTHROPIC_API_KEY=sk-ant-...` to `.env` and restart, or enter it below for this session:"
        )
        with st.expander("🔑 Enter Claude API Key for This Session (Temporary)", expanded=True):
            sess_in = st.text_input(
                "Anthropic API Key",
                value=st.session_state.get("session_anthropic_key", ""),
                type="password",
                placeholder="sk-ant-api03-...",
            )
            if st.button("Activate Claude API Key"):
                st.session_state["session_anthropic_key"] = sess_in.strip()
                st.rerun()

    subjects = db.get_subjects(user_id)
    if not subjects:
        render_empty_state(
            "Add a Subject for Personalized Tutoring",
            "You can still ask general study questions, or add a custom subject first so Claude knows your syllabus, marks, and exam dates.",
            "🧠",
        )

    # Subject & Topic context selectors
    sub_map = {"General / All Subjects": None}
    for s in subjects:
        sub_map[s["name"]] = s

    c1, c2, c3, c4 = st.columns([1.4, 1.4, 0.9, 0.9])
    sel_sub_label = c1.selectbox("Subject Context", list(sub_map.keys()))
    selected_sub = sub_map[sel_sub_label]

    topic_map: dict[str, dict[str, Any] | None] = {"All Topics": None}
    if selected_sub:
        for t in db.get_topics(user_id, selected_sub["id"]):
            topic_map[t["name"]] = t
    sel_top_label = c2.selectbox("Topic Context", list(topic_map.keys()))
    selected_top = topic_map[sel_top_label]

    speech_lang = c3.selectbox("Voice Lang", ["en-US", "en-GB", "ur-PK"], index=0)
    tts_enabled = c4.toggle("🔊 Read Aloud", value=False)

    # Quick-action prompt buttons covering every required AI Tutor skill
    st.markdown("**Quick AI Actions:**")
    q_cols = st.columns(4)
    quick_prompt: str | None = None
    target_lbl = sel_top_label if selected_top else sel_sub_label

    if q_cols[0].button("💡 Explain Simply", use_container_width=True):
        quick_prompt = f"Explain {target_lbl} in very simple language with clear examples."
    if q_cols[1].button("❓ Generate 5 MCQs", use_container_width=True):
        quick_prompt = f"Generate 5 exam-style MCQs on {target_lbl} with options A-D and an answer key."
    if q_cols[2].button("📝 Short & Long Qs", use_container_width=True):
        quick_prompt = f"Create 3 short questions and 2 long exam questions for {target_lbl} with key marking points."
    if q_cols[3].button("🃏 Flashcards", use_container_width=True):
        quick_prompt = f"Create 6 concise active-recall flashcards for {target_lbl}."

    q_cols2 = st.columns(4)
    if q_cols2[0].button("📄 Summarize Notes", use_container_width=True):
        quick_prompt = f"Summarize the key points and notes for {target_lbl} into bullet points."
    if q_cols2[1].button("🔍 Weak Areas & Revision", use_container_width=True):
        quick_prompt = "Identify my weak subjects and weak topics and tell me what I should revise before my exams."
    if q_cols2[2].button("📅 Weekly Study Plan", use_container_width=True):
        quick_prompt = f"Create a practical daily and weekly study plan focusing on {target_lbl} and my weak areas."
    if q_cols2[3].button("🔥 Study Motivation", use_container_width=True):
        quick_prompt = "Give me encouraging, practical study advice based on my current study hours and exam countdown."

    # Voice assistant bar (Web Speech API + native audio fallback)
    voice_mic = _get_voice_mic_component()
    voice_res = voice_mic(
        data={"lang": speech_lang},
        on_speech_change=_on_voice_trigger,
        key="voice_mic_widget",
    )
    voice_prompt: str | None = None
    if getattr(voice_res, "speech", None):
        last_spoken = st.session_state.get("_last_voice_prompt")
        if voice_res.speech != last_spoken:
            st.session_state["_last_voice_prompt"] = voice_res.speech
            voice_prompt = str(voice_res.speech)

    with st.expander("🎙️ Mobile / Browser Fallback Audio Recorder (Optional)"):
        recorded_audio = st.audio_input("Record your voice question")
        if recorded_audio is not None:
            audio_sig = f"{recorded_audio.name}_{recorded_audio.size}"
            if st.session_state.get("_last_audio_sig") != audio_sig:
                st.session_state["_last_audio_sig"] = audio_sig
                transcribed = _transcribe_audio_fallback(recorded_audio, lang_code=speech_lang)
                if transcribed:
                    voice_prompt = transcribed
                    st.info(f"Transcribed speech: **{transcribed}**")

    # Chat history display
    history = db.get_chat_history(user_id, limit=40)
    h_col1, h_col2 = st.columns([4, 1])
    h_col1.subheader("💬 Conversation")
    if history and h_col2.button("🗑️ Clear Chat", use_container_width=True):
        db.clear_chat_history(user_id)
        st.rerun()

    for turn in history:
        avatar = "🧑‍🎓" if turn["role"] == "user" else "🤖"
        with st.chat_message(turn["role"], avatar=avatar):
            if turn.get("subject_name"):
                ctx_badge = turn["subject_name"] + (f" · {turn['topic_name']}" if turn.get("topic_name") else "")
                voice_tag = " · 🎤 Voice" if turn.get("used_voice") else ""
                st.caption(f"{ctx_badge}{voice_tag}")
            st.markdown(turn["message"])

    typed_prompt = st.chat_input(f"Ask Claude anything about {target_lbl}...")
    active_prompt = typed_prompt or voice_prompt or quick_prompt
    used_voice = bool(voice_prompt)

    if active_prompt:
        sub_id = selected_sub["id"] if selected_sub else None
        top_id = selected_top["id"] if selected_top else None

        db.add_chat_message(
            user_id=user_id,
            role="user",
            message=active_prompt,
            subject_id=sub_id,
            topic_id=top_id,
            used_voice=used_voice,
        )
        with st.chat_message("user", avatar="🧑‍🎓"):
            if used_voice:
                st.caption("🎤 Voice input")
            st.markdown(active_prompt)

        with st.chat_message("assistant", avatar="🤖"):
            stream_iter, static_fallback = stream_claude_tutor(
                user_id=user_id,
                question=active_prompt,
                selected_subject=selected_sub,
                selected_topic=selected_top,
                chat_history=history,
            )
            if stream_iter is not None:
                reply_text = st.write_stream(stream_iter)
            else:
                reply_text = static_fallback or ""
                st.markdown(reply_text)

        db.add_chat_message(
            user_id=user_id,
            role="assistant",
            message=str(reply_text),
            subject_id=sub_id,
            topic_id=top_id,
            used_voice=False,
        )
        if tts_enabled and reply_text:
            st.session_state["_pending_tts"] = str(reply_text)
        st.rerun()

    pending_tts = st.session_state.pop("_pending_tts", None)
    if pending_tts:
        _speak_text_browser(pending_tts, lang_code=speech_lang)
    elif tts_enabled and history and history[-1]["role"] == "assistant":
        if st.button("🔊 Speak Last Reply"):
            _speak_text_browser(history[-1]["message"], lang_code=speech_lang)
