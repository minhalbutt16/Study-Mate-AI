"""AI Study Tutor (Google Gemini Free Tier & Anthropic Claude) with Web Speech STT & TTS."""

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

    docs = db.get_study_documents(
        user_id,
        subject_id=selected_subject["id"] if selected_subject else None,
        topic_id=selected_topic["id"] if selected_topic else None,
    )
    if docs:
        lines.append("\n--- Uploaded Study Materials (Books / Slides / Docs) ---")
        for d in docs[:3]:
            concepts = ", ".join(d.get("key_concepts", [])[:6])
            lines.append(f"Document: {d['filename']} ({d['word_count']} words) | Key Concepts: {concepts}")
            if d.get("calm_summary"):
                lines.append(f"Summary: {d['calm_summary'][:600]}")

    return "\n".join(lines)


def _get_secret_or_env(var_name: str, placeholder: str = "") -> str:
    """Read a credential from environment variables or st.secrets."""
    val = os.getenv(var_name, "").strip()
    if val and val != placeholder:
        return val
    try:
        sec = str(st.secrets.get(var_name, "")).strip()
        if sec and sec != placeholder:
            return sec
    except Exception:
        pass
    return ""


def _resolve_gemini_key() -> str:
    """Resolve GEMINI_API_KEY (or GOOGLE_API_KEY) from env, st.secrets, or session."""
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        key = _get_secret_or_env(name, "your_free_gemini_api_key_here")
        if key:
            return key
    try:
        return str(st.session_state.get("session_gemini_key", "")).strip()
    except Exception:
        return ""


def _resolve_api_key() -> str:
    """Resolve ANTHROPIC_API_KEY from environment, st.secrets, or session override."""
    key = _get_secret_or_env("ANTHROPIC_API_KEY", "your_anthropic_api_key_here")
    if key:
        return key
    try:
        return str(st.session_state.get("session_anthropic_key", "")).strip()
    except Exception:
        return ""


def resolve_ai_provider(preferred: str = "Auto") -> tuple[str, str]:
    """Return (provider_id, api_key) where provider_id is 'gemini', 'claude', or 'none'."""
    g_key = _resolve_gemini_key()
    c_key = _resolve_api_key()

    if preferred == "Google Gemini (Free Tier)":
        return ("gemini", g_key) if g_key else ("none", "")
    if preferred == "Anthropic Claude":
        return ("claude", c_key) if c_key else ("none", "")

    if g_key:
        return ("gemini", g_key)
    if c_key:
        return ("claude", c_key)
    return ("none", "")


def _format_gemini_input(question: str, chat_history: list[dict[str, Any]] | None) -> str:
    """Include recent conversation turns cleanly for stateless Gemini context continuity."""
    if not chat_history:
        return question
    recent = chat_history[-6:]
    lines = ["Previous conversation context:"]
    for turn in recent:
        who = "Student" if turn["role"] == "user" else "Tutor"
        lines.append(f"{who}: {turn['message']}")
    lines.append(f"\nCurrent Student Question: {question}")
    return "\n".join(lines)


def _offline_fallback_reply(prompt: str, context: str, subject_name: str, topic_name: str) -> str:
    """Provide a helpful offline study-coach response when no AI API key is configured/reachable."""
    q = prompt.lower()
    target = f"{subject_name} ({topic_name})" if topic_name and topic_name != "All Topics" else subject_name
    if "mcq" in q or "quiz" in q:
        return (
            f"**[Offline Practice Mode — Add a free `GEMINI_API_KEY` from Google AI Studio for full AI answers]**\n\n"
            f"Here is a quick active-recall framework for **{target}**:\n"
            "1. Define the core principle in one sentence without looking at notes.\n"
            "2. Identify the main formula, rule, or edge case most commonly tested.\n"
            "3. Write 2 compare/contrast examples and verify against your syllabus notes."
        )
    if "plan" in q or "revise" in q or "weak" in q:
        return (
            f"**[Offline Study Coach — Add a free `GEMINI_API_KEY` in `.env` for live AI tutoring]**\n\n"
            f"Based on your local records:\n```\n{context}\n```\n"
            f"**Recommended Next Steps for {target}:**\n"
            "- Run a 25-minute Pomodoro block on your lowest-completion topic.\n"
            "- Practice 5 exam-style questions without notes, then review mistakes.\n"
            "- Update your topic completion % and marks to refresh your ML prediction."
        )
    return (
        f"**[Offline Mode — No API Key Configured]**\n\n"
        f"I loaded your academic context for **{target}**. Get a **100% free Gemini API key** from "
        f"[Google AI Studio](https://aistudio.google.com/apikey) (no billing needed), add `GEMINI_API_KEY=...` to `.env` "
        f"(or paste it above for this session), and ask again for full explanations, MCQs, flashcards, and summaries!"
    )


def _build_tutor_system_prompt(context: str) -> str:
    return (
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


def _gemini_model_candidates() -> list[str]:
    """Return ordered free-tier Gemini model candidates for automatic failover."""
    primary = os.getenv("GEMINI_MODEL", "gemini-4-hydrogen").strip() or "gemini-4-hydrogen"
    fallbacks = ["gemini-4-hydrogen", "gemini-3.8-flash", "gemini-3.5-flash-lite"]
    ordered: list[str] = [primary]
    for m in fallbacks:
        if m not in ordered:
            ordered.append(m)
    return ordered


def ask_claude_tutor(
    user_id: int,
    question: str,
    selected_subject: dict[str, Any] | None = None,
    selected_topic: dict[str, Any] | None = None,
    chat_history: list[dict[str, Any]] | None = None,
    preferred_provider: str = "Auto",
) -> tuple[str, bool]:
    """Send a context-aware query to Gemini (Free Tier) or Claude.

    Returns (reply_text, used_live_ai).
    """
    provider, api_key = resolve_ai_provider(preferred_provider)
    context = build_student_context(user_id, selected_subject, selected_topic)
    sub_name = selected_subject["name"] if selected_subject else "General Studies"
    top_name = selected_topic["name"] if selected_topic else "All Topics"

    if provider == "none" or not api_key:
        return _offline_fallback_reply(question, context, sub_name, top_name), False

    system_prompt = _build_tutor_system_prompt(context)

    if provider == "gemini":
        from google import genai

        client = genai.Client(api_key=api_key)
        prompt_text = _format_gemini_input(question, chat_history)
        last_exc: Exception | None = None
        for gemini_model in _gemini_model_candidates():
            try:
                interaction = client.interactions.create(
                    model=gemini_model,
                    system_instruction=system_prompt,
                    input=prompt_text,
                    generation_config={"max_output_tokens": 1400},
                )
                reply = (interaction.output_text or "").strip()
                if reply:
                    return reply, True
            except Exception as exc:
                last_exc = exc
                err_txt = str(exc).lower()
                if any(tok in err_txt for tok in ("503", "429", "unavailable", "high demand", "overloaded", "not_found")):
                    continue
                break
        fallback = _offline_fallback_reply(question, context, sub_name, top_name)
        return f"⚠️ Gemini API notice (`{type(last_exc).__name__ if last_exc else 'Error'}`): {last_exc}\n\n{fallback}", False

    model_name = os.getenv("CLAUDE_MODEL", "claude-sonnet-4-5").strip() or "claude-sonnet-4-5"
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
    preferred_provider: str = "Auto",
) -> tuple[Iterator[str] | None, str | None]:
    """Stream text chunks from Gemini or Claude when configured; else return fallback text."""
    provider, api_key = resolve_ai_provider(preferred_provider)
    context = build_student_context(user_id, selected_subject, selected_topic)
    sub_name = selected_subject["name"] if selected_subject else "General Studies"
    top_name = selected_topic["name"] if selected_topic else "All Topics"

    if provider == "none" or not api_key:
        return None, _offline_fallback_reply(question, context, sub_name, top_name)

    system_prompt = _build_tutor_system_prompt(context)

    if provider == "gemini":
        prompt_text = _format_gemini_input(question, chat_history)

        def _gemini_gen() -> Iterator[str]:
            from google import genai

            client = genai.Client(api_key=api_key)
            last_exc: Exception | None = None
            for gemini_model in _gemini_model_candidates():
                yielded_any = False
                try:
                    stream = client.interactions.create(
                        model=gemini_model,
                        system_instruction=system_prompt,
                        input=prompt_text,
                        generation_config={"max_output_tokens": 1400},
                        stream=True,
                    )
                    for event in stream:
                        if getattr(event, "event_type", "") == "step.delta":
                            delta = getattr(event, "delta", None)
                            if getattr(delta, "type", "") == "text" and getattr(delta, "text", None):
                                yielded_any = True
                                yield delta.text
                    if yielded_any:
                        return
                except Exception as exc:
                    last_exc = exc
                    err_txt = str(exc).lower()
                    if not yielded_any and any(
                        tok in err_txt for tok in ("503", "429", "unavailable", "high demand", "overloaded", "not_found")
                    ):
                        continue
                    break
            yield f"\n\n⚠️ Gemini API error (`{type(last_exc).__name__ if last_exc else 'Error'}`): {last_exc}\n\n"
            yield _offline_fallback_reply(question, context, sub_name, top_name)

        return _gemini_gen(), None

    model_name = os.getenv("CLAUDE_MODEL", "claude-sonnet-4-5").strip() or "claude-sonnet-4-5"
    messages: list[dict[str, str]] = []
    if chat_history:
        for turn in chat_history[-8:]:
            role = "assistant" if turn["role"] == "assistant" else "user"
            messages.append({"role": role, "content": turn["message"]})
    messages.append({"role": "user", "content": question})

    def _claude_gen() -> Iterator[str]:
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

    return _claude_gen(), None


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
    """Render the AI Study Tutor page (Free-Tier Gemini or Claude) with STT and TTS."""
    st.title("🧠 AI Study Tutor & Voice Assistant")
    st.caption("Powered by Google Gemini (Free Tier) or Anthropic Claude. Ask by typing or speaking — the AI sees your subject, topic notes, marks, and weak areas.")

    p_col1, p_col2 = st.columns([2, 1])
    preferred_provider = p_col2.selectbox(
        "AI Provider",
        ["Auto", "Google Gemini (Free Tier)", "Anthropic Claude"],
        index=0,
    )
    active_provider, active_key = resolve_ai_provider(preferred_provider)

    if active_provider == "gemini":
        p_col1.success("✨ Connected to **Google Gemini (Free Tier)** — ready for live AI tutoring!")
    elif active_provider == "claude":
        p_col1.success("🤖 Connected to **Anthropic Claude** — ready for live AI tutoring!")
    else:
        st.warning(
            "🔑 **No Free/Paid AI Key Active Yet:** Get a **100% Free Gemini API Key** (no credit card needed) at "
            "[Google AI Studio](https://aistudio.google.com/apikey), add `GEMINI_API_KEY=...` to `.env`, "
            "or paste it below for this session:"
        )
        with st.expander("🔑 Paste Free Gemini API Key (or Claude Key) for This Session", expanded=True):
            t_gem, t_cla = st.tabs(["✨ Free Gemini Key (Recommended)", "🤖 Claude Key (Optional)"])
            with t_gem:
                gem_in = st.text_input(
                    "Google Gemini API Key (Free Tier)",
                    value=st.session_state.get("session_gemini_key", ""),
                    type="password",
                    placeholder="AIza...",
                )
                if st.button("Activate Free Gemini Key", type="primary"):
                    st.session_state["session_gemini_key"] = gem_in.strip()
                    st.rerun()
            with t_cla:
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

    typed_prompt = st.chat_input(f"Ask AI Tutor anything about {target_lbl}...")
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
                preferred_provider=preferred_provider,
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
