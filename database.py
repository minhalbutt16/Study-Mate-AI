"""SQLite database layer for StudyMate AI.

Manages connection handling, relational schema creation with foreign-key
cascades, per-user isolated CRUD operations, and opt-in demo data loading.
"""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterator

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DB_PATH = BASE_DIR / "data" / "studymate.db"


def get_db_path() -> Path:
    """Return the active SQLite database path (supports STUDYMATE_DB_PATH override)."""
    override = os.getenv("STUDYMATE_DB_PATH", "").strip()
    return Path(override) if override else DEFAULT_DB_PATH


@contextmanager
def get_connection() -> Iterator[sqlite3.Connection]:
    """Yield a SQLite connection with Row factory and foreign keys enabled."""
    db_path = get_db_path()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    """Create all required tables safely if they do not already exist."""
    with get_connection() as conn:
        # Guard against legacy single-user Flask tables lacking user_id
        sub_cols = [r[1] for r in conn.execute("PRAGMA table_info(subjects)").fetchall()]
        if sub_cols and "user_id" not in sub_cols:
            conn.execute("ALTER TABLE subjects RENAME TO legacy_flask_subjects")
            sess_cols = [r[1] for r in conn.execute("PRAGMA table_info(sessions)").fetchall()]
            if sess_cols:
                conn.execute("ALTER TABLE sessions RENAME TO legacy_flask_sessions")

        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE COLLATE NOCASE,
                password_hash TEXT NOT NULL,
                salt TEXT NOT NULL,
                daily_study_goal_hrs REAL NOT NULL DEFAULT 4.0,
                fcm_token TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS subjects (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                name TEXT NOT NULL,
                exam_date TEXT,
                target_marks REAL NOT NULL DEFAULT 80.0,
                difficulty TEXT NOT NULL DEFAULT 'Medium',
                color TEXT NOT NULL DEFAULT '#6366F1',
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS topics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                subject_id INTEGER NOT NULL,
                name TEXT NOT NULL,
                difficulty TEXT NOT NULL DEFAULT 'Medium',
                status TEXT NOT NULL DEFAULT 'Not Started',
                completion_pct REAL NOT NULL DEFAULT 0.0,
                revision_count INTEGER NOT NULL DEFAULT 0,
                notes TEXT NOT NULL DEFAULT '',
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
                FOREIGN KEY (subject_id) REFERENCES subjects(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS study_sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                subject_id INTEGER NOT NULL,
                topic_id INTEGER,
                mode TEXT NOT NULL DEFAULT 'Timer',
                focused_seconds INTEGER NOT NULL DEFAULT 0,
                paused_seconds INTEGER NOT NULL DEFAULT 0,
                total_seconds INTEGER NOT NULL DEFAULT 0,
                started_at TEXT NOT NULL,
                ended_at TEXT NOT NULL,
                study_date TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
                FOREIGN KEY (subject_id) REFERENCES subjects(id) ON DELETE CASCADE,
                FOREIGN KEY (topic_id) REFERENCES topics(id) ON DELETE SET NULL
            );

            CREATE TABLE IF NOT EXISTS performance_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                subject_id INTEGER NOT NULL,
                record_type TEXT NOT NULL,
                title TEXT NOT NULL,
                score REAL NOT NULL,
                max_score REAL NOT NULL DEFAULT 100.0,
                percentage REAL NOT NULL,
                attendance_pct REAL NOT NULL DEFAULT 100.0,
                self_confidence INTEGER NOT NULL DEFAULT 5,
                recorded_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
                FOREIGN KEY (subject_id) REFERENCES subjects(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS ai_chats (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                subject_id INTEGER,
                topic_id INTEGER,
                role TEXT NOT NULL,
                message TEXT NOT NULL,
                used_voice INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
                FOREIGN KEY (subject_id) REFERENCES subjects(id) ON DELETE SET NULL,
                FOREIGN KEY (topic_id) REFERENCES topics(id) ON DELETE SET NULL
            );

            CREATE TABLE IF NOT EXISTS study_plans (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                plan_date TEXT NOT NULL,
                subject_id INTEGER NOT NULL,
                topic_id INTEGER,
                activity TEXT NOT NULL,
                recommended_minutes INTEGER NOT NULL DEFAULT 45,
                priority_score REAL NOT NULL DEFAULT 0.0,
                is_completed INTEGER NOT NULL DEFAULT 0,
                completed_at TEXT,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
                FOREIGN KEY (subject_id) REFERENCES subjects(id) ON DELETE CASCADE,
                FOREIGN KEY (topic_id) REFERENCES topics(id) ON DELETE SET NULL
            );

            CREATE TABLE IF NOT EXISTS reminders (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                subject_id INTEGER,
                topic_id INTEGER,
                reminder_type TEXT NOT NULL,
                title TEXT NOT NULL,
                message TEXT NOT NULL DEFAULT '',
                due_at TEXT NOT NULL,
                is_active INTEGER NOT NULL DEFAULT 1,
                is_sent INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
                FOREIGN KEY (subject_id) REFERENCES subjects(id) ON DELETE CASCADE,
                FOREIGN KEY (topic_id) REFERENCES topics(id) ON DELETE SET NULL
            );

            CREATE TABLE IF NOT EXISTS study_documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                subject_id INTEGER NOT NULL,
                topic_id INTEGER,
                filename TEXT NOT NULL,
                file_type TEXT NOT NULL,
                word_count INTEGER NOT NULL DEFAULT 0,
                extracted_text TEXT NOT NULL DEFAULT '',
                calm_summary TEXT NOT NULL DEFAULT '',
                key_concepts_json TEXT NOT NULL DEFAULT '[]',
                difficulty_estimate TEXT NOT NULL DEFAULT 'Medium',
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
                FOREIGN KEY (subject_id) REFERENCES subjects(id) ON DELETE CASCADE,
                FOREIGN KEY (topic_id) REFERENCES topics(id) ON DELETE SET NULL
            );

            CREATE TABLE IF NOT EXISTS generated_prep_sets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                document_id INTEGER,
                subject_id INTEGER NOT NULL,
                topic_id INTEGER,
                title TEXT NOT NULL,
                mcqs_json TEXT NOT NULL DEFAULT '[]',
                short_questions_json TEXT NOT NULL DEFAULT '[]',
                long_questions_json TEXT NOT NULL DEFAULT '[]',
                last_quiz_score REAL,
                attempts_count INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
                FOREIGN KEY (document_id) REFERENCES study_documents(id) ON DELETE CASCADE,
                FOREIGN KEY (subject_id) REFERENCES subjects(id) ON DELETE CASCADE,
                FOREIGN KEY (topic_id) REFERENCES topics(id) ON DELETE SET NULL
            );
            """
        )


def _rows_to_dicts(rows: list[sqlite3.Row]) -> list[dict[str, Any]]:
    return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# User Operations
# ---------------------------------------------------------------------------

def create_user(
    name: str,
    email: str,
    password_hash: str,
    salt: str,
    daily_study_goal_hrs: float = 4.0,
) -> int:
    with get_connection() as conn:
        cur = conn.execute(
            """
            INSERT INTO users (name, email, password_hash, salt, daily_study_goal_hrs)
            VALUES (?, ?, ?, ?, ?)
            """,
            (name.strip(), email.strip().lower(), password_hash, salt, float(daily_study_goal_hrs)),
        )
        return int(cur.lastrowid)


def get_user_by_email(email: str) -> dict[str, Any] | None:
    with get_connection() as conn:
        row = conn.execute(
            "SELECT * FROM users WHERE email = ? COLLATE NOCASE",
            (email.strip().lower(),),
        ).fetchone()
    return dict(row) if row else None


def get_user_by_id(user_id: int) -> dict[str, Any] | None:
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    return dict(row) if row else None


def update_user_settings(
    user_id: int,
    daily_study_goal_hrs: float | None = None,
    fcm_token: str | None = None,
) -> None:
    with get_connection() as conn:
        if daily_study_goal_hrs is not None:
            conn.execute(
                "UPDATE users SET daily_study_goal_hrs = ? WHERE id = ?",
                (float(daily_study_goal_hrs), user_id),
            )
        if fcm_token is not None:
            conn.execute(
                "UPDATE users SET fcm_token = ? WHERE id = ?",
                (fcm_token.strip(), user_id),
            )


# ---------------------------------------------------------------------------
# Subject Operations
# ---------------------------------------------------------------------------

def add_subject(
    user_id: int,
    name: str,
    exam_date: str | None = None,
    target_marks: float = 80.0,
    difficulty: str = "Medium",
    color: str = "#6366F1",
) -> int:
    with get_connection() as conn:
        cur = conn.execute(
            """
            INSERT INTO subjects (user_id, name, exam_date, target_marks, difficulty, color)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (user_id, name.strip(), exam_date, float(target_marks), difficulty, color),
        )
        return int(cur.lastrowid)


def get_subjects(user_id: int) -> list[dict[str, Any]]:
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM subjects WHERE user_id = ? ORDER BY created_at ASC, id ASC",
            (user_id,),
        ).fetchall()
    return _rows_to_dicts(rows)


def get_subject(user_id: int, subject_id: int) -> dict[str, Any] | None:
    with get_connection() as conn:
        row = conn.execute(
            "SELECT * FROM subjects WHERE id = ? AND user_id = ?",
            (subject_id, user_id),
        ).fetchone()
    return dict(row) if row else None


def update_subject(
    user_id: int,
    subject_id: int,
    name: str,
    exam_date: str | None,
    target_marks: float,
    difficulty: str,
    color: str,
) -> None:
    with get_connection() as conn:
        conn.execute(
            """
            UPDATE subjects
            SET name = ?, exam_date = ?, target_marks = ?, difficulty = ?, color = ?
            WHERE id = ? AND user_id = ?
            """,
            (name.strip(), exam_date, float(target_marks), difficulty, color, subject_id, user_id),
        )


def delete_subject(user_id: int, subject_id: int) -> None:
    with get_connection() as conn:
        conn.execute(
            "DELETE FROM subjects WHERE id = ? AND user_id = ?",
            (subject_id, user_id),
        )


# ---------------------------------------------------------------------------
# Topic Operations
# ---------------------------------------------------------------------------

def add_topic(
    user_id: int,
    subject_id: int,
    name: str,
    difficulty: str = "Medium",
    status: str = "Not Started",
    completion_pct: float = 0.0,
    revision_count: int = 0,
    notes: str = "",
) -> int:
    with get_connection() as conn:
        cur = conn.execute(
            """
            INSERT INTO topics (
                user_id, subject_id, name, difficulty, status,
                completion_pct, revision_count, notes
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                subject_id,
                name.strip(),
                difficulty,
                status,
                max(0.0, min(100.0, float(completion_pct))),
                max(0, int(revision_count)),
                notes.strip(),
            ),
        )
        return int(cur.lastrowid)


def get_topics(user_id: int, subject_id: int | None = None) -> list[dict[str, Any]]:
    with get_connection() as conn:
        if subject_id is not None:
            rows = conn.execute(
                """
                SELECT t.*, s.name AS subject_name
                FROM topics t
                JOIN subjects s ON s.id = t.subject_id
                WHERE t.user_id = ? AND t.subject_id = ?
                ORDER BY t.id ASC
                """,
                (user_id, subject_id),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT t.*, s.name AS subject_name
                FROM topics t
                JOIN subjects s ON s.id = t.subject_id
                WHERE t.user_id = ?
                ORDER BY s.name ASC, t.id ASC
                """,
                (user_id,),
            ).fetchall()
    return _rows_to_dicts(rows)


def update_topic(
    user_id: int,
    topic_id: int,
    name: str,
    difficulty: str,
    status: str,
    completion_pct: float,
    revision_count: int,
    notes: str,
) -> None:
    with get_connection() as conn:
        conn.execute(
            """
            UPDATE topics
            SET name = ?, difficulty = ?, status = ?, completion_pct = ?,
                revision_count = ?, notes = ?, updated_at = CURRENT_TIMESTAMP
            WHERE id = ? AND user_id = ?
            """,
            (
                name.strip(),
                difficulty,
                status,
                max(0.0, min(100.0, float(completion_pct))),
                max(0, int(revision_count)),
                notes.strip(),
                topic_id,
                user_id,
            ),
        )


def increment_topic_progress(
    user_id: int,
    topic_id: int,
    completion_delta: float = 15.0,
    revision_delta: int = 1,
) -> None:
    """Boost completion and revision count when a planner task is completed."""
    with get_connection() as conn:
        row = conn.execute(
            "SELECT completion_pct, revision_count, status FROM topics WHERE id = ? AND user_id = ?",
            (topic_id, user_id),
        ).fetchone()
        if not row:
            return
        new_pct = min(100.0, float(row["completion_pct"]) + float(completion_delta))
        new_rev = int(row["revision_count"]) + int(revision_delta)
        new_status = row["status"]
        if new_pct >= 95.0:
            new_status = "Mastered"
        elif new_rev >= 2 and new_pct >= 70.0:
            new_status = "Revised"
        elif new_pct >= 40.0 and new_status in ("Not Started", "Learning"):
            new_status = "Practicing"
        elif new_pct > 0.0 and new_status == "Not Started":
            new_status = "Learning"
        conn.execute(
            """
            UPDATE topics
            SET completion_pct = ?, revision_count = ?, status = ?, updated_at = CURRENT_TIMESTAMP
            WHERE id = ? AND user_id = ?
            """,
            (new_pct, new_rev, new_status, topic_id, user_id),
        )


def delete_topic(user_id: int, topic_id: int) -> None:
    with get_connection() as conn:
        conn.execute(
            "DELETE FROM topics WHERE id = ? AND user_id = ?",
            (topic_id, user_id),
        )


# ---------------------------------------------------------------------------
# Study Session Operations
# ---------------------------------------------------------------------------

def add_study_session(
    user_id: int,
    subject_id: int,
    topic_id: int | None,
    mode: str,
    focused_seconds: int,
    paused_seconds: int,
    total_seconds: int,
    started_at: str,
    ended_at: str,
    study_date: str | None = None,
) -> int:
    s_date = study_date or started_at[:10]
    with get_connection() as conn:
        cur = conn.execute(
            """
            INSERT INTO study_sessions (
                user_id, subject_id, topic_id, mode,
                focused_seconds, paused_seconds, total_seconds,
                started_at, ended_at, study_date
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                subject_id,
                topic_id,
                mode,
                max(0, int(focused_seconds)),
                max(0, int(paused_seconds)),
                max(0, int(total_seconds)),
                started_at,
                ended_at,
                s_date,
            ),
        )
        return int(cur.lastrowid)


def get_study_sessions(
    user_id: int,
    subject_id: int | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> list[dict[str, Any]]:
    query = """
        SELECT ss.*, s.name AS subject_name, s.color AS subject_color,
               t.name AS topic_name
        FROM study_sessions ss
        JOIN subjects s ON s.id = ss.subject_id
        LEFT JOIN topics t ON t.id = ss.topic_id
        WHERE ss.user_id = ?
    """
    params: list[Any] = [user_id]
    if subject_id is not None:
        query += " AND ss.subject_id = ?"
        params.append(subject_id)
    if start_date:
        query += " AND ss.study_date >= ?"
        params.append(start_date)
    if end_date:
        query += " AND ss.study_date <= ?"
        params.append(end_date)
    query += " ORDER BY ss.started_at DESC"
    with get_connection() as conn:
        rows = conn.execute(query, params).fetchall()
    return _rows_to_dicts(rows)


# ---------------------------------------------------------------------------
# Performance Records Operations
# ---------------------------------------------------------------------------

def add_performance_record(
    user_id: int,
    subject_id: int,
    record_type: str,
    title: str,
    score: float,
    max_score: float = 100.0,
    attendance_pct: float = 100.0,
    self_confidence: int = 5,
    recorded_at: str | None = None,
) -> int:
    safe_max = max(1.0, float(max_score))
    pct = max(0.0, min(100.0, (float(score) / safe_max) * 100.0))
    ts = recorded_at or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with get_connection() as conn:
        cur = conn.execute(
            """
            INSERT INTO performance_records (
                user_id, subject_id, record_type, title, score, max_score,
                percentage, attendance_pct, self_confidence, recorded_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                subject_id,
                record_type,
                title.strip(),
                float(score),
                safe_max,
                round(pct, 2),
                max(0.0, min(100.0, float(attendance_pct))),
                max(1, min(10, int(self_confidence))),
                ts,
            ),
        )
        return int(cur.lastrowid)


def get_performance_records(
    user_id: int,
    subject_id: int | None = None,
    record_type: str | None = None,
) -> list[dict[str, Any]]:
    query = """
        SELECT pr.*, s.name AS subject_name
        FROM performance_records pr
        JOIN subjects s ON s.id = pr.subject_id
        WHERE pr.user_id = ?
    """
    params: list[Any] = [user_id]
    if subject_id is not None:
        query += " AND pr.subject_id = ?"
        params.append(subject_id)
    if record_type:
        query += " AND pr.record_type = ?"
        params.append(record_type)
    query += " ORDER BY pr.recorded_at DESC, pr.id DESC"
    with get_connection() as conn:
        rows = conn.execute(query, params).fetchall()
    return _rows_to_dicts(rows)


def delete_performance_record(user_id: int, record_id: int) -> None:
    with get_connection() as conn:
        conn.execute(
            "DELETE FROM performance_records WHERE id = ? AND user_id = ?",
            (record_id, user_id),
        )


# ---------------------------------------------------------------------------
# AI Chat History Operations
# ---------------------------------------------------------------------------

def add_chat_message(
    user_id: int,
    role: str,
    message: str,
    subject_id: int | None = None,
    topic_id: int | None = None,
    used_voice: bool = False,
) -> int:
    with get_connection() as conn:
        cur = conn.execute(
            """
            INSERT INTO ai_chats (user_id, subject_id, topic_id, role, message, used_voice)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (user_id, subject_id, topic_id, role, message, 1 if used_voice else 0),
        )
        return int(cur.lastrowid)


def get_chat_history(user_id: int, limit: int = 50) -> list[dict[str, Any]]:
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT c.*, s.name AS subject_name, t.name AS topic_name
            FROM ai_chats c
            LEFT JOIN subjects s ON s.id = c.subject_id
            LEFT JOIN topics t ON t.id = c.topic_id
            WHERE c.user_id = ?
            ORDER BY c.id DESC
            LIMIT ?
            """,
            (user_id, limit),
        ).fetchall()
    return list(reversed(_rows_to_dicts(rows)))


def clear_chat_history(user_id: int) -> None:
    with get_connection() as conn:
        conn.execute("DELETE FROM ai_chats WHERE user_id = ?", (user_id,))


# ---------------------------------------------------------------------------
# Smart Study Plan Operations
# ---------------------------------------------------------------------------

def replace_study_plan(user_id: int, plan_date: str, tasks: list[dict[str, Any]]) -> None:
    with get_connection() as conn:
        conn.execute(
            "DELETE FROM study_plans WHERE user_id = ? AND plan_date = ?",
            (user_id, plan_date),
        )
        for task in tasks:
            conn.execute(
                """
                INSERT INTO study_plans (
                    user_id, plan_date, subject_id, topic_id,
                    activity, recommended_minutes, priority_score, is_completed
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, 0)
                """,
                (
                    user_id,
                    plan_date,
                    task["subject_id"],
                    task.get("topic_id"),
                    task["activity"],
                    int(task["recommended_minutes"]),
                    float(task.get("priority_score", 0.0)),
                ),
            )


def get_study_plan(user_id: int, plan_date: str | None = None) -> list[dict[str, Any]]:
    target_date = plan_date or datetime.now().strftime("%Y-%m-%d")
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT sp.*, s.name AS subject_name, s.color AS subject_color,
                   t.name AS topic_name
            FROM study_plans sp
            JOIN subjects s ON s.id = sp.subject_id
            LEFT JOIN topics t ON t.id = sp.topic_id
            WHERE sp.user_id = ? AND sp.plan_date = ?
            ORDER BY sp.is_completed ASC, sp.priority_score DESC, sp.id ASC
            """,
            (user_id, target_date),
        ).fetchall()
    return _rows_to_dicts(rows)


def set_plan_task_completed(user_id: int, task_id: int, completed: bool) -> dict[str, Any] | None:
    with get_connection() as conn:
        row = conn.execute(
            "SELECT * FROM study_plans WHERE id = ? AND user_id = ?",
            (task_id, user_id),
        ).fetchone()
        if not row:
            return None
        completed_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S") if completed else None
        conn.execute(
            "UPDATE study_plans SET is_completed = ?, completed_at = ? WHERE id = ? AND user_id = ?",
            (1 if completed else 0, completed_at, task_id, user_id),
        )
    return dict(row)


# ---------------------------------------------------------------------------
# Reminders Operations
# ---------------------------------------------------------------------------

def add_reminder(
    user_id: int,
    reminder_type: str,
    title: str,
    message: str,
    due_at: str,
    subject_id: int | None = None,
    topic_id: int | None = None,
) -> int:
    with get_connection() as conn:
        cur = conn.execute(
            """
            INSERT INTO reminders (
                user_id, subject_id, topic_id, reminder_type, title, message, due_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (user_id, subject_id, topic_id, reminder_type, title.strip(), message.strip(), due_at),
        )
        return int(cur.lastrowid)


def get_reminders(user_id: int, active_only: bool = False) -> list[dict[str, Any]]:
    query = """
        SELECT r.*, s.name AS subject_name, t.name AS topic_name
        FROM reminders r
        LEFT JOIN subjects s ON s.id = r.subject_id
        LEFT JOIN topics t ON t.id = r.topic_id
        WHERE r.user_id = ?
    """
    if active_only:
        query += " AND r.is_active = 1"
    query += " ORDER BY r.is_active DESC, r.due_at ASC, r.id DESC"
    with get_connection() as conn:
        rows = conn.execute(query, (user_id,)).fetchall()
    return _rows_to_dicts(rows)


def toggle_reminder(user_id: int, reminder_id: int, is_active: bool) -> None:
    with get_connection() as conn:
        conn.execute(
            "UPDATE reminders SET is_active = ? WHERE id = ? AND user_id = ?",
            (1 if is_active else 0, reminder_id, user_id),
        )


def mark_reminder_sent(user_id: int, reminder_id: int) -> None:
    with get_connection() as conn:
        conn.execute(
            "UPDATE reminders SET is_sent = 1 WHERE id = ? AND user_id = ?",
            (reminder_id, user_id),
        )


def delete_reminder(user_id: int, reminder_id: int) -> None:
    with get_connection() as conn:
        conn.execute(
            "DELETE FROM reminders WHERE id = ? AND user_id = ?",
            (reminder_id, user_id),
        )


# ---------------------------------------------------------------------------
# Study Documents & Auto-Generated Prep Sets
# ---------------------------------------------------------------------------

def add_study_document(
    user_id: int,
    subject_id: int,
    filename: str,
    file_type: str,
    extracted_text: str,
    calm_summary: str = "",
    key_concepts: list[str] | None = None,
    difficulty_estimate: str = "Medium",
    topic_id: int | None = None,
) -> int:
    words = len(extracted_text.split())
    concepts_json = json.dumps(key_concepts or [], ensure_ascii=False)
    with get_connection() as conn:
        cur = conn.execute(
            """
            INSERT INTO study_documents (
                user_id, subject_id, topic_id, filename, file_type, word_count,
                extracted_text, calm_summary, key_concepts_json, difficulty_estimate
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                subject_id,
                topic_id,
                filename.strip(),
                file_type.strip().lower(),
                words,
                extracted_text,
                calm_summary.strip(),
                concepts_json,
                difficulty_estimate,
            ),
        )
        return int(cur.lastrowid)


def get_study_documents(
    user_id: int,
    subject_id: int | None = None,
    topic_id: int | None = None,
) -> list[dict[str, Any]]:
    query = """
        SELECT d.*, s.name AS subject_name, s.color AS subject_color,
               t.name AS topic_name
        FROM study_documents d
        JOIN subjects s ON s.id = d.subject_id
        LEFT JOIN topics t ON t.id = d.topic_id
        WHERE d.user_id = ?
    """
    params: list[Any] = [user_id]
    if subject_id is not None:
        query += " AND d.subject_id = ?"
        params.append(subject_id)
    if topic_id is not None:
        query += " AND d.topic_id = ?"
        params.append(topic_id)
    query += " ORDER BY d.created_at DESC, d.id DESC"
    with get_connection() as conn:
        rows = conn.execute(query, params).fetchall()
    result = _rows_to_dicts(rows)
    for item in result:
        try:
            item["key_concepts"] = json.loads(item.get("key_concepts_json") or "[]")
        except json.JSONDecodeError:
            item["key_concepts"] = []
    return result


def delete_study_document(user_id: int, doc_id: int) -> None:
    with get_connection() as conn:
        conn.execute(
            "DELETE FROM study_documents WHERE id = ? AND user_id = ?",
            (doc_id, user_id),
        )


def save_prep_set(
    user_id: int,
    subject_id: int,
    title: str,
    mcqs: list[dict[str, Any]],
    short_questions: list[dict[str, Any]],
    long_questions: list[dict[str, Any]],
    document_id: int | None = None,
    topic_id: int | None = None,
) -> int:
    with get_connection() as conn:
        cur = conn.execute(
            """
            INSERT INTO generated_prep_sets (
                user_id, document_id, subject_id, topic_id, title,
                mcqs_json, short_questions_json, long_questions_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                document_id,
                subject_id,
                topic_id,
                title.strip(),
                json.dumps(mcqs, ensure_ascii=False),
                json.dumps(short_questions, ensure_ascii=False),
                json.dumps(long_questions, ensure_ascii=False),
            ),
        )
        return int(cur.lastrowid)


def get_prep_sets(
    user_id: int,
    subject_id: int | None = None,
    document_id: int | None = None,
) -> list[dict[str, Any]]:
    query = """
        SELECT p.*, s.name AS subject_name, t.name AS topic_name, d.filename AS document_name
        FROM generated_prep_sets p
        JOIN subjects s ON s.id = p.subject_id
        LEFT JOIN topics t ON t.id = p.topic_id
        LEFT JOIN study_documents d ON d.id = p.document_id
        WHERE p.user_id = ?
    """
    params: list[Any] = [user_id]
    if subject_id is not None:
        query += " AND p.subject_id = ?"
        params.append(subject_id)
    if document_id is not None:
        query += " AND p.document_id = ?"
        params.append(document_id)
    query += " ORDER BY p.created_at DESC, p.id DESC"
    with get_connection() as conn:
        rows = conn.execute(query, params).fetchall()
    items = _rows_to_dicts(rows)
    for item in items:
        for src_col, dest_key in (
            ("mcqs_json", "mcqs"),
            ("short_questions_json", "short_questions"),
            ("long_questions_json", "long_questions"),
        ):
            try:
                item[dest_key] = json.loads(item.get(src_col) or "[]")
            except json.JSONDecodeError:
                item[dest_key] = []
    return items


def record_prep_quiz_attempt(user_id: int, prep_id: int, score_pct: float) -> None:
    with get_connection() as conn:
        conn.execute(
            """
            UPDATE generated_prep_sets
            SET last_quiz_score = ?, attempts_count = attempts_count + 1
            WHERE id = ? AND user_id = ?
            """,
            (round(float(score_pct), 1), prep_id, user_id),
        )


def delete_prep_set(user_id: int, prep_id: int) -> None:
    with get_connection() as conn:
        conn.execute(
            "DELETE FROM generated_prep_sets WHERE id = ? AND user_id = ?",
            (prep_id, user_id),
        )


# ---------------------------------------------------------------------------
# Demo Data Management (Opt-In Only)
# ---------------------------------------------------------------------------

def clear_user_data(user_id: int) -> None:
    """Remove all study data belonging to a user while preserving the account."""
    with get_connection() as conn:
        conn.execute("DELETE FROM generated_prep_sets WHERE user_id = ?", (user_id,))
        conn.execute("DELETE FROM study_documents WHERE user_id = ?", (user_id,))
        conn.execute("DELETE FROM reminders WHERE user_id = ?", (user_id,))
        conn.execute("DELETE FROM study_plans WHERE user_id = ?", (user_id,))
        conn.execute("DELETE FROM ai_chats WHERE user_id = ?", (user_id,))
        conn.execute("DELETE FROM performance_records WHERE user_id = ?", (user_id,))
        conn.execute("DELETE FROM study_sessions WHERE user_id = ?", (user_id,))
        conn.execute("DELETE FROM topics WHERE user_id = ?", (user_id,))
        conn.execute("DELETE FROM subjects WHERE user_id = ?", (user_id,))


def load_demo_data(user_id: int) -> bool:
    """Populate rich sample data ONLY when explicitly requested by the user."""
    if get_subjects(user_id):
        return False

    today = datetime.now()
    demo_subjects = [
        {
            "name": "Data Structures & Algorithms",
            "exam_date": (today + timedelta(days=14)).strftime("%Y-%m-%d"),
            "target_marks": 85.0,
            "difficulty": "Hard",
            "color": "#6366F1",
            "topics": [
                ("Dynamic Programming", "Hard", "Learning", 35.0, 1, "Focus on memoization vs tabulation and knapsack variants."),
                ("Graph Traversal (BFS/DFS & Dijkstra)", "Medium", "Practicing", 65.0, 2, "Review shortest path edge cases and cycle detection."),
                ("Binary Search Trees & AVL", "Medium", "Revised", 85.0, 3, "Rotations LL, RR, LR, RL and time complexities."),
            ],
            "records": [
                ("Quiz", "Quiz 1: Trees & Recursion", 62, 100, 92, 5),
                ("Quiz", "Quiz 2: Graph Algorithms", 54, 100, 90, 4),
                ("Assignment", "Assignment 1: DP Lab", 74, 100, 92, 5),
                ("Previous Exam", "Midterm Exam", 58, 100, 91, 4),
            ],
            "sessions": [
                (0, 1, 5400, 300, "Pomodoro", 18),
                (1, 0, 3600, 180, "Timer", 16),
                (3, 1, 4200, 240, "Pomodoro", 19),
            ],
        },
        {
            "name": "Database Management Systems",
            "exam_date": (today + timedelta(days=21)).strftime("%Y-%m-%d"),
            "target_marks": 88.0,
            "difficulty": "Medium",
            "color": "#10B981",
            "topics": [
                ("Normalization (1NF to BCNF)", "Medium", "Mastered", 95.0, 4, "Functional dependencies and lossless join decomposition."),
                ("SQL Joins & Subqueries", "Easy", "Mastered", 90.0, 3, "Practice window functions and nested aggregations."),
                ("Transactions & Concurrency Control", "Hard", "Practicing", 55.0, 1, "2PL, serializability graphs, and ACID isolation levels."),
            ],
            "records": [
                ("Quiz", "Quiz 1: ER Modeling & SQL", 88, 100, 96, 8),
                ("Quiz", "Quiz 2: Normalization", 84, 100, 95, 8),
                ("Assignment", "Assignment 1: Schema Design", 92, 100, 96, 9),
                ("Previous Exam", "Midterm Exam", 83, 100, 96, 8),
            ],
            "sessions": [
                (0, 0, 4500, 120, "Timer", 10),
                (2, 2, 5100, 300, "Pomodoro", 15),
                (4, 1, 3000, 60, "Timer", 20),
            ],
        },
        {
            "name": "Linear Algebra",
            "exam_date": (today + timedelta(days=9)).strftime("%Y-%m-%d"),
            "target_marks": 80.0,
            "difficulty": "Hard",
            "color": "#EC4899",
            "topics": [
                ("Eigenvalues & Eigenvectors", "Hard", "Learning", 40.0, 1, "Characteristic polynomials and diagonalization steps."),
                ("Vector Spaces & Basis", "Medium", "Practicing", 60.0, 2, "Rank-nullity theorem and linear independence proofs."),
            ],
            "records": [
                ("Quiz", "Quiz 1: Matrices & Determinants", 51, 100, 82, 4),
                ("Quiz", "Quiz 2: Vector Spaces", 48, 100, 80, 3),
                ("Assignment", "Problem Set 1", 60, 100, 82, 4),
                ("Previous Exam", "Midterm Exam", 52, 100, 81, 4),
            ],
            "sessions": [
                (1, 0, 2700, 300, "Timer", 21),
                (5, 1, 2400, 120, "Pomodoro", 17),
            ],
        },
    ]

    first_sub_id: int | None = None
    first_topic_id: int | None = None
    for sub_idx, sub in enumerate(demo_subjects):
        sub_id = add_subject(
            user_id=user_id,
            name=sub["name"],
            exam_date=sub["exam_date"],
            target_marks=sub["target_marks"],
            difficulty=sub["difficulty"],
            color=sub["color"],
        )
        if sub_idx == 0:
            first_sub_id = sub_id
        topic_ids: list[int] = []
        for t_name, t_diff, t_status, t_pct, t_rev, t_notes in sub["topics"]:
            tid = add_topic(
                user_id=user_id,
                subject_id=sub_id,
                name=t_name,
                difficulty=t_diff,
                status=t_status,
                completion_pct=t_pct,
                revision_count=t_rev,
                notes=t_notes,
            )
            topic_ids.append(tid)
        if sub_idx == 0 and topic_ids:
            first_topic_id = topic_ids[0]

        for idx, (r_type, r_title, score, max_s, att, conf) in enumerate(sub["records"]):
            rec_dt = (today - timedelta(days=(len(sub["records"]) - idx) * 4)).strftime("%Y-%m-%d %H:%M:%S")
            add_performance_record(
                user_id=user_id,
                subject_id=sub_id,
                record_type=r_type,
                title=r_title,
                score=score,
                max_score=max_s,
                attendance_pct=att,
                self_confidence=conf,
                recorded_at=rec_dt,
            )

        for days_ago, t_idx, focused, paused, mode, hour in sub["sessions"]:
            dt_start = (today - timedelta(days=days_ago)).replace(hour=hour, minute=15, second=0, microsecond=0)
            dt_end = dt_start + timedelta(seconds=focused + paused)
            add_study_session(
                user_id=user_id,
                subject_id=sub_id,
                topic_id=topic_ids[t_idx] if t_idx < len(topic_ids) else None,
                mode=mode,
                focused_seconds=focused,
                paused_seconds=paused,
                total_seconds=focused + paused,
                started_at=dt_start.strftime("%Y-%m-%d %H:%M:%S"),
                ended_at=dt_end.strftime("%Y-%m-%d %H:%M:%S"),
                study_date=dt_start.strftime("%Y-%m-%d"),
            )

    add_reminder(
        user_id=user_id,
        reminder_type="Exam Countdown",
        title="Linear Algebra Exam in 9 Days",
        message="Prioritize Eigenvalues & Eigenvectors practice questions today.",
        due_at=(today + timedelta(hours=3)).strftime("%Y-%m-%d %H:%M"),
    )
    add_reminder(
        user_id=user_id,
        reminder_type="Daily Study",
        title="Evening Focused Study Block",
        message="Complete 2 Pomodoro cycles on Dynamic Programming.",
        due_at=today.replace(hour=19, minute=0).strftime("%Y-%m-%d %H:%M"),
    )

    if first_sub_id is not None:
        sample_doc_text = (
            "Dynamic Programming (DP) solves complex problems by breaking them down into simpler "
            "overlapping subproblems and storing each subproblem solution once (memoization or tabulation). "
            "Key properties are Optimal Substructure and Overlapping Subproblems. Classic examples include "
            "0/1 Knapsack, Longest Common Subsequence (LCS), and Fibonacci sequence."
        )
        doc_id = add_study_document(
            user_id=user_id,
            subject_id=first_sub_id,
            topic_id=first_topic_id,
            filename="Dynamic_Programming_Notes.txt",
            file_type="txt",
            extracted_text=sample_doc_text,
            calm_summary=(
                "Take a breath — Dynamic Programming is just smart caching! Break a big problem into smaller "
                "steps, solve each step once, and reuse the answer instead of recalculating it."
            ),
            key_concepts=["Optimal Substructure", "Overlapping Subproblems", "Memoization (Top-Down)", "Tabulation (Bottom-Up)", "0/1 Knapsack"],
            difficulty_estimate="Medium",
        )
        save_prep_set(
            user_id=user_id,
            subject_id=first_sub_id,
            topic_id=first_topic_id,
            document_id=doc_id,
            title="Dynamic Programming — Calm Prep Pack",
            mcqs=[
                {
                    "question": "Which two properties make a problem suitable for Dynamic Programming?",
                    "options": [
                        "Randomness and Greedy Choice",
                        "Optimal Substructure and Overlapping Subproblems",
                        "Sorting and Binary Search",
                        "Graph Cycles and Backtracking",
                    ],
                    "answer_index": 1,
                    "explanation": "DP works when optimal sub-solutions combine into the global optimum and subproblems repeat.",
                },
                {
                    "question": "What is Top-Down Dynamic Programming commonly called?",
                    "options": ["Tabulation", "Memoization", "Hashing", "Greedy Pruning"],
                    "answer_index": 1,
                    "explanation": "Memoization uses recursion plus a cache to store already-computed subproblems.",
                },
            ],
            short_questions=[
                {
                    "question": "Explain the difference between Memoization and Tabulation in 2-3 lines.",
                    "model_answer": "Memoization is top-down recursion with caching, computing only needed states. Tabulation is bottom-up iteration filling a DP table from base cases.",
                }
            ],
            long_questions=[
                {
                    "question": "Describe how Dynamic Programming solves the 0/1 Knapsack problem and state its time complexity.",
                    "answer_outline": "1. Define state dp[i][w] as max value using first i items within capacity w.\n2. Base case: dp[0][w] = 0.\n3. Transition: either skip item i or include it if weight[i] <= w.\n4. Time & Space complexity: O(n * W).",
                }
            ],
        )
    return True
