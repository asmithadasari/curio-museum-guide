import sqlite3
from contextlib import contextmanager
from typing import Iterator, Optional
from backend.config import DB_PATH

VALID_LENGTHS = {"short", "medium", "detailed"}
VALID_STYLES = {"simple", "storyteller", "scholarly"}
VALID_LANGUAGES = {"English", "Hindi", "Telugu"}

DEFAULT_PREFERENCES = {
    "response_length": "medium",
    "style": "simple",
    "language": "English",
}


def init_db() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with get_db() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                email TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS preferences (
                user_id INTEGER PRIMARY KEY,
                response_length TEXT NOT NULL DEFAULT 'medium',
                style TEXT NOT NULL DEFAULT 'simple',
                language TEXT NOT NULL DEFAULT 'English',
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            )
            """
        )
        conn.commit()


@contextmanager
def get_db() -> Iterator[sqlite3.Connection]:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
    finally:
        conn.close()


def create_user(name: str, email: str, password_hash: str) -> dict:
    normalized_email = email.strip().lower()
    with get_db() as conn:
        cur = conn.execute(
            "INSERT INTO users (name, email, password_hash) VALUES (?, ?, ?)",
            (name.strip(), normalized_email, password_hash),
        )
        user_id = cur.lastrowid
        conn.execute(
            """
            INSERT INTO preferences (user_id, response_length, style, language)
            VALUES (?, ?, ?, ?)
            """,
            (
                user_id,
                DEFAULT_PREFERENCES["response_length"],
                DEFAULT_PREFERENCES["style"],
                DEFAULT_PREFERENCES["language"],
            ),
        )
        conn.commit()
        row = conn.execute(
            "SELECT id, name, email FROM users WHERE id = ?", (user_id,)
        ).fetchone()
    return dict(row)


def get_user_by_email(email: str) -> Optional[dict]:
    normalized_email = email.strip().lower()
    with get_db() as conn:
        row = conn.execute(
            "SELECT id, name, email, password_hash FROM users WHERE email = ?",
            (normalized_email,),
        ).fetchone()
    return dict(row) if row else None


def get_user_by_id(user_id: int) -> Optional[dict]:
    with get_db() as conn:
        row = conn.execute(
            "SELECT id, name, email FROM users WHERE id = ?",
            (user_id,),
        ).fetchone()
    return dict(row) if row else None


def get_preferences(user_id: int) -> dict:
    with get_db() as conn:
        row = conn.execute(
            "SELECT response_length, style, language FROM preferences WHERE user_id = ?",
            (user_id,),
        ).fetchone()
    if not row:
        return dict(DEFAULT_PREFERENCES)
    return dict(row)


def update_preferences(user_id: int, response_length: str, style: str, language: str) -> dict:
    with get_db() as conn:
        conn.execute(
            """
            INSERT INTO preferences (user_id, response_length, style, language, updated_at)
            VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(user_id) DO UPDATE SET
                response_length = excluded.response_length,
                style = excluded.style,
                language = excluded.language,
                updated_at = CURRENT_TIMESTAMP
            """,
            (user_id, response_length, style, language),
        )
        conn.commit()
    return get_preferences(user_id)

