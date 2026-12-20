"""Reminders, smart alerts, PWA browser notifications, and optional FCM push support."""

from __future__ import annotations

import os
from datetime import date, datetime, timedelta
from typing import Any

import streamlit as st

import database as db
from tracker import compute_study_stats
from utils import REMINDER_TYPES, days_until, render_badge, render_empty_state


def inject_pwa_head_tags() -> None:
    """Inject PWA manifest, mobile web-app tags, and Service Worker registration."""
    st.iframe(
        """
        <script>
        (function() {
            try {
                const win = window.parent;
                const doc = win.document;
                if (!doc.querySelector('link[rel="manifest"]')) {
                    const manifest = doc.createElement('link');
                    manifest.rel = 'manifest';
                    manifest.href = '/manifest.json';
                    doc.head.appendChild(manifest);
                }
                const metas = [
                    ['theme-color', '#6366F1'],
                    ['apple-mobile-web-app-capable', 'yes'],
                    ['mobile-web-app-capable', 'yes'],
                    ['apple-mobile-web-app-status-bar-style', 'black-translucent'],
                    ['apple-mobile-web-app-title', 'StudyMate AI']
                ];
                for (const [name, content] of metas) {
                    if (!doc.querySelector(`meta[name="${name}"]`)) {
                        const m = doc.createElement('meta');
                        m.name = name;
                        m.content = content;
                        doc.head.appendChild(m);
                    }
                }
                if (!doc.querySelector('link[rel="apple-touch-icon"]')) {
                    const apple = doc.createElement('link');
                    apple.rel = 'apple-touch-icon';
                    apple.href = '/app/static/icons/icon-192.png';
                    doc.head.appendChild(apple);
                }
                if (!win.__smInstallHooked) {
                    win.__smInstallHooked = true;
                    win.addEventListener('beforeinstallprompt', (e) => {
                        e.preventDefault();
                        win.__smInstallPrompt = e;
                    });
                }
                if ('serviceWorker' in win.navigator && !win.__smSwRegistered) {
                    win.__smSwRegistered = true;
                    win.navigator.serviceWorker.register('/sw.js', { scope: '/' }).catch(() => {
                        win.navigator.serviceWorker.register('/app/static/sw.js').catch(() => {});
                    });
                }
            } catch (e) {}
        })();
        </script>
        """,
        height=1,
    )


def send_fcm_push(fcm_token: str, title: str, body: str) -> tuple[bool, str]:
    """Send an optional push notification via Firebase Cloud Messaging (firebase-admin)."""
    creds_path = os.getenv("FIREBASE_CREDENTIALS_PATH", "").strip()
    if not fcm_token.strip():
        return False, "No FCM device token saved for this student."
    if not creds_path or not os.path.exists(creds_path):
        return False, "Set FIREBASE_CREDENTIALS_PATH in .env to enable Firebase Cloud Messaging push."

    try:
        import firebase_admin
        from firebase_admin import credentials, messaging

        if not firebase_admin._apps:
            cred = credentials.Certificate(creds_path)
            firebase_admin.initialize_app(cred)

        msg = messaging.Message(
            notification=messaging.Notification(title=title, body=body),
            token=fcm_token.strip(),
        )
        msg_id = messaging.send(msg)
        return True, f"Push notification sent via FCM (id: {msg_id})."
    except ImportError:
        return False, "Optional package `firebase-admin` is not installed (`pip install firebase-admin`)."
    except Exception as exc:
        return False, f"FCM push error: {exc}"


def generate_smart_reminders(user_id: int) -> int:
    """Create non-duplicate automatic reminders from exams, incomplete topics, and study streaks."""
    existing = db.get_reminders(user_id, active_only=False)
    existing_titles = {r["title"] for r in existing}
    created = 0
    now = datetime.now()

    subjects = db.get_subjects(user_id)
    for s in subjects:
        rem = days_until(s.get("exam_date"))
        if rem is not None and 0 <= rem <= 10:
            title = f"Exam Countdown: {s['name']} in {rem} day(s)"
            if title not in existing_titles:
                db.add_reminder(
                    user_id=user_id,
                    subject_id=s["id"],
                    reminder_type="Exam Countdown",
                    title=title,
                    message=f"Target: {s['target_marks']:.0f}%. Focus on weak topics & past papers.",
                    due_at=(now + timedelta(hours=2)).strftime("%Y-%m-%d %H:%M"),
                )
                created += 1

    topics = db.get_topics(user_id)
    for t in topics:
        if float(t["completion_pct"]) < 50.0:
            title = f"Incomplete Topic: {t['name']} ({t['completion_pct']:.0f}%)"
            if title not in existing_titles:
                db.add_reminder(
                    user_id=user_id,
                    subject_id=t["subject_id"],
                    topic_id=t["id"],
                    reminder_type="Incomplete Topic",
                    title=title,
                    message=f"Finish {t['subject_name']} -> {t['name']} to boost exam readiness.",
                    due_at=(now + timedelta(hours=4)).strftime("%Y-%m-%d %H:%M"),
                )
                created += 1
                break  # Add top urgent incomplete topic at a time

    stats = compute_study_stats(user_id)
    if stats["today_seconds"] == 0 and subjects:
        title = f"Protect Your {stats['current_streak']}-Day Study Streak"
        if title not in existing_titles:
            db.add_reminder(
                user_id=user_id,
                reminder_type="Study Streak",
                title=title,
                message="Log at least one 25-minute Pomodoro session today to keep your streak alive!",
                due_at=now.replace(hour=20, minute=0).strftime("%Y-%m-%d %H:%M"),
            )
            created += 1

    return created


def get_due_reminders(user_id: int) -> list[dict[str, Any]]:
    """Return active reminders for dashboard alerts."""
    return db.get_reminders(user_id, active_only=True)


def render_reminders_page(user_id: int) -> None:
    """Render Reminders management, Browser Notification controls, PWA guide, and FCM setup."""
    st.title("🔔 Reminders, PWA & Push Notifications")
    st.caption("Manage study reminders, install StudyMate AI as a mobile/desktop app (PWA), and configure browser or FCM alerts.")

    col_a, col_b = st.columns([1.6, 1])
    with col_a:
        with st.expander("➕ Create Custom Reminder", expanded=True):
            subjects = db.get_subjects(user_id)
            sub_map = {"None / General": None}
            for s in subjects:
                sub_map[s["name"]] = s["id"]

            with st.form("add_reminder_form", clear_on_submit=True):
                r_type = st.selectbox("Reminder Category", REMINDER_TYPES)
                r_sub = st.selectbox("Linked Subject (Optional)", list(sub_map.keys()))
                r_title = st.text_input("Reminder Title *", placeholder="e.g., Revise Graph Algorithms before Quiz")
                r_msg = st.text_area("Message", placeholder="Short actionable reminder note...")
                d1, d2 = st.columns(2)
                r_date = d1.date_input("Date", value=date.today())
                r_time = d2.time_input("Time", value=datetime.now().replace(minute=0, second=0).time())

                if st.form_submit_button("Save Reminder", type="primary", use_container_width=True):
                    if not r_title.strip():
                        st.error("Reminder title is required.")
                    else:
                        due_str = f"{r_date.strftime('%Y-%m-%d')} {r_time.strftime('%H:%M')}"
                        db.add_reminder(
                            user_id=user_id,
                            subject_id=sub_map[r_sub],
                            reminder_type=r_type,
                            title=r_title,
                            message=r_msg,
                            due_at=due_str,
                        )
                        st.success("Reminder saved to database!")
                        st.rerun()

    with col_b:
        st.markdown('<div class="sm-card">', unsafe_allow_html=True)
        st.subheader("📲 PWA & Browser Alerts")
        st.write("Enable browser notifications for Pomodoro breaks, daily study reminders, and exam countdowns.")
        st.iframe(
            """
            <div style="display:flex; flex-direction:column; gap:0.5rem; font-family:system-ui,sans-serif;">
                <button id="req-btn" style="padding:0.55rem 0.9rem; border:none; border-radius:10px; background:#6366F1; color:#fff; font-weight:700; cursor:pointer;">
                    🔔 Enable Browser Notifications
                </button>
                <button id="test-btn" style="padding:0.5rem 0.9rem; border:1px solid #6366F1; border-radius:10px; background:transparent; color:#6366F1; font-weight:700; cursor:pointer;">
                    🚀 Send Test Notification
                </button>
                <div id="notif-status" style="font-size:0.82rem; color:#94A3B8;"></div>
            </div>
            <script>
            const stEl = document.getElementById("notif-status");
            const updateStatus = () => {
                if (!("Notification" in window)) {
                    stEl.textContent = "Notifications not supported in this browser.";
                } else {
                    stEl.textContent = "Permission status: " + Notification.permission;
                }
            };
            updateStatus();
            document.getElementById("req-btn").onclick = async () => {
                if (!("Notification" in window)) return;
                await Notification.requestPermission();
                updateStatus();
            };
            document.getElementById("test-btn").onclick = () => {
                if ("Notification" in window && Notification.permission === "granted") {
                    new Notification("StudyMate AI", {
                        body: "Reminders are active! Time for a focused study block.",
                        icon: "/app/static/icons/icon-192.png"
                    });
                } else {
                    stEl.textContent = "Click 'Enable Browser Notifications' first.";
                }
            };
            </script>
            """,
            height=135,
        )
        if st.button("⚡ Auto-Generate Smart Reminders", use_container_width=True):
            added = generate_smart_reminders(user_id)
            if added:
                st.success(f"Generated {added} smart reminder(s) from your exams & weak topics!")
            else:
                st.info("Your smart reminders are already up to date.")
            st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)

    st.subheader("📋 Saved Reminders")
    reminders = db.get_reminders(user_id, active_only=False)
    if not reminders:
        render_empty_state(
            "No Reminders Yet",
            "Create a custom reminder above or click 'Auto-Generate Smart Reminders' to get exam & streak alerts.",
            "🔔",
        )
    else:
        type_colors = {
            "Daily Study": "#6366F1",
            "Subject Revision": "#8B5CF6",
            "Quiz Prep": "#06B6D4",
            "Exam Countdown": "#EF4444",
            "Incomplete Topic": "#F59E0B",
            "Study Streak": "#10B981",
        }
        for r in reminders:
            rid = r["id"]
            col_info, col_act1, col_act2 = st.columns([6.5, 1.3, 1.2])
            badge_col = type_colors.get(r["reminder_type"], "#6366F1")
            state_badge = render_badge("Active", "#10B981") if r["is_active"] else render_badge("Paused", "#64748B")
            sub_tag = f" · {r['subject_name']}" if r.get("subject_name") else ""
            col_info.markdown(
                f"""
                <div class="sm-card" style="border-left:4px solid {badge_col};">
                    <div>
                        <b>{r['title']}</b> &nbsp;{render_badge(r['reminder_type'], badge_col)} &nbsp;{state_badge}
                    </div>
                    <div style="font-size:0.85rem; color:var(--sm-muted); margin-top:0.25rem;">
                        Due: <b>{r['due_at']}</b>{sub_tag}
                        {" — " + r['message'] if r['message'] else ""}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            btn_lbl = "Pause" if r["is_active"] else "Enable"
            if col_act1.button(btn_lbl, key=f"tog_rem_{rid}", use_container_width=True):
                db.toggle_reminder(user_id, rid, not bool(r["is_active"]))
                st.rerun()
            if col_act2.button("Delete", key=f"del_rem_{rid}", use_container_width=True):
                db.delete_reminder(user_id, rid)
                st.rerun()

    with st.expander("📲 How to Open & Install StudyMate AI on Your Phone (Android / iPhone)", expanded=True):
        from utils import get_local_ip

        lan_ip = get_local_ip()
        st.iframe(
            """
            <div style="display:flex; flex-direction:column; gap:0.5rem; font-family:system-ui,sans-serif;">
                <button id="pwa-install-btn" style="padding:0.6rem 1rem; border:none; border-radius:10px; background:#10B981; color:#fff; font-weight:700; cursor:pointer;">
                    📲 Install StudyMate AI App Now
                </button>
                <div id="pwa-install-msg" style="font-size:0.84rem; color:#94A3B8;"></div>
            </div>
            <script>
            const msgEl = document.getElementById("pwa-install-msg");
            const btnEl = document.getElementById("pwa-install-btn");
            const pWin = window.parent;
            const refreshState = () => {
                if (pWin.matchMedia && pWin.matchMedia('(display-mode: standalone)').matches) {
                    msgEl.textContent = "✅ StudyMate AI is already running in installed App mode!";
                    btnEl.style.display = "none";
                } else if (!pWin.isSecureContext) {
                    msgEl.textContent = "⚠️ Opened over plain HTTP (" + pWin.location.origin + "). Open the HTTPS link from run_mobile_app.bat to enable 1-tap Mobile App install.";
                } else if (pWin.__smInstallPrompt) {
                    msgEl.textContent = "✅ Ready to install as a standalone app!";
                } else {
                    msgEl.textContent = "Tap 'Install StudyMate AI App Now' or use browser menu -> Install App / Add to Home Screen.";
                }
            };
            refreshState();
            btnEl.onclick = async () => {
                const promptEvent = pWin.__smInstallPrompt;
                if (promptEvent) {
                    promptEvent.prompt();
                    const choice = await promptEvent.userChoice;
                    msgEl.textContent = choice.outcome === "accepted" ? "✅ Installing StudyMate AI..." : "Install cancelled.";
                    pWin.__smInstallPrompt = null;
                } else {
                    msgEl.textContent = pWin.isSecureContext
                        ? "In Chrome tap ⋮ -> 'Install app' (or 'Add to Home screen'). On iPhone Safari tap Share (⬆️) -> 'Add to Home Screen'."
                        : "Open the HTTPS link from run_mobile_app.bat on your phone first (browsers block app install over plain http://192.168.x.x).";
                }
            };
            </script>
            """,
            height=95,
        )
        st.markdown(
            f"""
            **1-Click Mobile App Mode (`run_mobile_app.bat`):**
            - Double-click **`run_mobile_app.bat`** on your PC — it starts StudyMate AI with root PWA support AND opens an **`https://....trycloudflare.com`** link that works on **Wi-Fi and Mobile Data**!
            - **Android (Chrome):** Open the `https://` link → tap **📲 Install StudyMate AI App Now** (or **⋮ → Install app**).
            - **iPhone (Safari):** Open the `https://` link → tap **Share (⬆️) → Add to Home Screen**.
            - **Local Wi-Fi Browser Only:** `http://{lan_ip}:8501` *(browser tab only; HTTPS is required by Android/iOS for full app installation)*.
            """
        )

    with st.expander("📱 Optional Firebase Cloud Messaging (FCM) Setup for Mobile Push"):
        user = db.get_user_by_id(user_id) or {}
        current_token = user.get("fcm_token", "")
        with st.form("fcm_token_form"):
            token_in = st.text_input(
                "FCM Device Registration Token",
                value=current_token,
                placeholder="Paste mobile/browser FCM token (optional)",
            )
            c_save, c_send = st.columns(2)
            if c_save.form_submit_button("💾 Save FCM Token", use_container_width=True):
                db.update_user_settings(user_id, fcm_token=token_in)
                st.success("FCM token saved.")
                st.rerun()
            if c_send.form_submit_button("📲 Send Test FCM Push", use_container_width=True):
                db.update_user_settings(user_id, fcm_token=token_in)
                ok, msg = send_fcm_push(
                    token_in,
                    "StudyMate AI Reminder",
                    "Your mobile push notification channel is connected!",
                )
                if ok:
                    st.success(msg)
                else:
                    st.warning(msg)
