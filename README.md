# 🎓 StudyMate AI — Personalized Study Tracking & Exam Readiness Platform

**StudyMate AI** is a modern, responsive, AI-powered study tracking and exam preparation web application built with **Python, Streamlit, SQLite, Pandas, Scikit-learn, Plotly, Anthropic Claude API, and Browser Web Speech / TTS**.

Every student gets a **private account** and creates their **own custom subjects, chapters/topics, exam dates, targets, study sessions, and academic records** — with **zero fixed or hardcoded subjects** (optional sample data is available exclusively via a **"Load Demo Data"** button).

---

## ✨ Key Features

1. **Private Student Accounts (`auth.py`)**: Sign up and log in with name, email, and PBKDF2-salted hashed passwords. Strict `user_id` isolation across every SQLite table.
2. **Custom Subjects, Topics & Performance (`subjects.py`)**: Add, edit, and delete unlimited subjects (with exam dates, targets, difficulty, colors), chapters/topics (difficulty, status, completion %, revision count, syllabus notes), and assessment records (Quizzes, Assignments, Previous Exams, Attendance %, Self-Confidence 1–10).
3. **Books, Slides & Stress-Free Auto-Prep (`documents.py`)**: Upload **PDF books, Word docs (`.docx`), PowerPoint slides (`.pptx`), or text notes**. Automatically extracts topics, generates a calm 5-minute summary, builds interactive **MCQs, Short Questions, and Long Questions** (with model answers), and logs quiz scores directly into ML predictions.
4. **Live Study Tracker & Pomodoro (`tracker.py`)**: Non-blocking real-time study stopwatch and **25m / 5m Pomodoro** mode tracking focused time, pause time, today/weekly/monthly hours, study streaks, most productive time of day, and best/weakest subjects.
4. **ML Exam Score & Readiness Predictor (`prediction.py`)**: Compares **Linear Regression** and **Random Forest Regressor** across 9 features (`study_hours_per_week`, `avg_quiz_score`, `assignment_completion`, `topic_completion_pct`, `revision_count`, `days_remaining`, `self_confidence`, `subject_difficulty`, `previous_exam_score`). Outputs predicted marks, readiness %, risk level (**Safe ≥75%**, **Needs Improvement 60–74%**, **High Risk <60%**), weak subjects/topics, feature importances, and an interactive What-If simulator.
5. **Claude AI Tutor + Speech-to-Text & TTS (`ai_tutor.py`)**: Context-aware streaming chat powered by `ANTHROPIC_API_KEY`. Explains topics, creates study plans, generates MCQs / short & long questions / flashcards, summarizes notes, identifies weak areas, and supports **Browser Web Speech API** voice input + **SpeechSynthesis** read-aloud (plus `st.audio_input` fallback).
6. **Smart Study Planner (`planner.py`)**: Generates prioritized daily schedules (`Revise`, `Practice Questions`, `Watch Lecture`, `Solve Past Paper`, `Take Quiz`) and automatically updates topic completion & ML predictions when tasks are marked complete.
7. **Reminders, PWA & Optional FCM Push (`reminders.py`, `static/`)**: Database-persisted reminders across 6 categories, smart auto-alerts, browser Notification API integration, installable **PWA** (`manifest.json` + `sw.js`), and optional **Firebase Cloud Messaging (FCM)** support.
8. **Interactive Analytics & PDF/CSV Reports (`analytics.py`)**: Date & subject filters, 8+ Plotly charts (including Study Streak Calendar heatmap), Dark/Light mode switcher, and one-click **PDF** (`fpdf2`) and **CSV** progress report downloads.

---

## 📁 Folder Structure

```text
study_tracker_ai/
├── .streamlit/
│   └── config.toml        # Static file serving & base theme config
├── app.py                 # Main Streamlit entrypoint, navigation, dashboard
├── database.py            # SQLite schema, connection & per-user CRUD
├── auth.py                # Registration, login, salted PBKDF2 hashing
├── subjects.py            # Custom subjects, topics & marks management
├── tracker.py             # Live study timer, Pomodoro 25/5 & streaks
├── prediction.py          # Linear Regression & Random Forest ML models
├── ai_tutor.py            # Claude API tutor + Web Speech STT & TTS
├── planner.py             # Smart study planner + prediction feedback loop
├── reminders.py           # Reminders, browser notifications & optional FCM
├── analytics.py           # Plotly charts, filters & PDF/CSV exports
├── utils.py               # Theme CSS, KPI cards, badges, date helpers
├── static/
│   ├── manifest.json      # PWA manifest
│   ├── sw.js              # Service worker
│   └── icons/             # PWA app icons (192x192, 512x512)
├── tests/
│   └── test_studymate.py  # Automated pytest suite
├── .env.example           # Environment variables template
├── requirements.txt       # Python dependencies
└── README.md              # Documentation & exhibition script
```

---

## 🚀 Setup Instructions

### 1. Create & Activate Virtual Environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install Dependencies

```powershell
pip install -r requirements.txt
```

### 3. Configure Environment Variables (Free Gemini Tier Supported)

Copy `.env.example` to `.env` and add a **free Gemini API key** from [Google AI Studio](https://aistudio.google.com/apikey) (no paid subscription required), or an optional Anthropic Claude key:

```powershell
Copy-Item .env.example .env
```

Edit `.env`:
```env
GEMINI_API_KEY=your_free_gemini_api_key_here
GEMINI_MODEL=gemini-4-hydrogen
```

> **Note:** Never hard-code API keys in source files. If no key is set during setup, StudyMate AI gracefully uses an offline study-coach fallback without crashing, and you can also paste your free key temporarily inside the **AI Study Tutor** page.

### 4. Run the Application (1-Click or CLI)

**Windows 1-Click Direct Launch (Desktop + Mobile Wi-Fi):**
Double-click [`run_studymate.bat`](run_studymate.bat) (or run `.\run_studymate.bat` in terminal). It automatically uses `.venv`, binds to `0.0.0.0:8501`, prints your Mobile Wi-Fi URL (`http://<PC_IP>:8501`), and opens `http://localhost:8501`.

**Or run manually from CLI:**
```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

#### Running & Installing as a Mobile App (Android / iPhone)
- **1-Click Installable Mobile App (Recommended — Wi-Fi & Mobile Data):**
  1. Double-click **[`run_mobile_app.bat`](run_mobile_app.bat)** (`pwa_proxy.py` + `cloudflared` HTTPS tunnel).
  2. Open the printed **`https://....trycloudflare.com`** link on your phone (mobile browsers require HTTPS for app installation and microphone input).
  3. **Android (Chrome):** Tap **⋮ → Install app** (or tap **Install StudyMate AI App Now** inside **Reminders & PWA**).
  4. **iPhone (Safari):** Tap **Share (⬆️) → Add to Home Screen**.
- **Same Wi-Fi Browser Only:** Double-click [`run_studymate.bat`](run_studymate.bat) and open `http://<YOUR_PC_IP>:8501` *(allow TCP port `8501` via [`allow_mobile_wifi.bat`](allow_mobile_wifi.bat) if blocked)*.
- **Permanent 24/7 Cloud URL:** Push this repo to GitHub and deploy free on [Streamlit Community Cloud](https://share.streamlit.io).

### 5. Run Automated Tests

```powershell
pytest tests/ -v
```

---

## 📱 Optional: PWA & Firebase Cloud Messaging (FCM)

- **PWA Install**: Because `.streamlit/config.toml` sets `enableStaticServing = true`, `manifest.json`, `sw.js`, and icons are served at `/app/static/`. On Chrome/Edge/Android, click **"Install StudyMate AI"** from the browser address bar or menu.
- **Optional FCM Push**: Install `firebase-admin`, download your Firebase service-account JSON, set `FIREBASE_CREDENTIALS_PATH` in `.env`, and paste your device registration token inside **Reminders & PWA**.

---

## 🎤 University Exhibition Presentation Script (3-Minute Demo Flow)

1. **Hook & Account Privacy (20s)**: *"Welcome to StudyMate AI. Unlike static planners with preset courses, every student creates a private account and defines their own subjects, syllabus topics, and exam targets."* -> Sign up or log in.
2. **Custom Setup / Demo Load (25s)**: *"Let's add a custom subject or click 'Load Demo Data' to populate sample university subjects, chapters, and quiz marks."* -> Open **Subjects & Marks** to show custom difficulty, exam countdown, and notes.
3. **Live Focus Tracking (25s)**: *"Students track real-time focus using our Standard Timer or 25/5 Pomodoro mode."* -> Open **Live Study Timer**, click **Start Study**, pause briefly, then **Stop & Save Session** to show today's hours & streak updating live.
4. **Machine Learning Score Predictor (40s)**: *"Next, Scikit-learn trains both Linear Regression and a Random Forest Regressor across 9 student features — weekly hours, quiz averages, topic completion, revisions, confidence, and days before the exam."* -> Open **AI Predictions**, point out **Safe / Needs Improvement / High Risk** badges, feature importances, and drag the **What-If Simulator** slider.
5. **Voice-Enabled Claude AI Tutor (40s)**: *"When a student struggles with a weak topic, they select it and either type or tap the microphone."* -> Open **Claude AI Tutor**, select a weak subject/topic, click **Tap to Speak** (or **Generate 5 MCQs**), and toggle **Read Aloud**.
6. **Smart Planner & Analytics (30s)**: *"Finally, the Smart Planner builds today's schedule around weak topics — checking off a task automatically updates topic progress and recalculates AI predictions! And in Analytics, students view heatmaps and export a full PDF or CSV progress report."*
