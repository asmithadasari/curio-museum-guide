import sqlite3
from contextlib import contextmanager
from typing import Any, Iterator, Optional

import backend.config as cfg

VALID_LENGTHS = {"short", "medium", "detailed"}
VALID_STYLES = {"simple", "storyteller", "scholarly"}
VALID_LANGUAGES = {"English", "Hindi", "Telugu"}

DEFAULT_PREFERENCES = {
    "response_length": "medium",
    "style": "simple",
    "language": "English",
}

# Keep DB_PATH reference for callers/tests that override backend.db.DB_PATH
DB_PATH = cfg.DB_PATH


def _postgres_url() -> str:
    url = cfg.DATABASE_URL
    if url.startswith("postgres://"):
        url = "postgresql://" + url[len("postgres://") :]
    return url


def _using_postgres() -> bool:
    url = _postgres_url()
    return url.startswith("postgresql://")


def _adapt_sql(sql: str) -> str:
    return sql.replace("?", "%s") if _using_postgres() else sql


@contextmanager
def get_db() -> Iterator[Any]:
    if _using_postgres():
        import psycopg
        from psycopg.rows import dict_row

        conn = psycopg.connect(_postgres_url(), row_factory=dict_row, connect_timeout=10)
        try:
            yield conn
        finally:
            conn.close()
    else:
        db_path = DB_PATH if DB_PATH != cfg.DB_PATH else cfg.DB_PATH
        db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
        finally:
            conn.close()


def init_db() -> None:
    id_column = "SERIAL PRIMARY KEY" if _using_postgres() else "INTEGER PRIMARY KEY AUTOINCREMENT"
    with get_db() as conn:
        conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS users (
                id {id_column},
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


def create_user(name: str, email: str, password_hash: str) -> dict:
    normalized_email = email.strip().lower()
    with get_db() as conn:
        row = conn.execute(
            _adapt_sql(
                "INSERT INTO users (name, email, password_hash) VALUES (?, ?, ?) "
                "RETURNING id, name, email"
            ),
            (name.strip(), normalized_email, password_hash),
        ).fetchone()
        user = dict(row)
        conn.execute(
            _adapt_sql(
                """
                INSERT INTO preferences (user_id, response_length, style, language)
                VALUES (?, ?, ?, ?)
                """
            ),
            (
                user["id"],
                DEFAULT_PREFERENCES["response_length"],
                DEFAULT_PREFERENCES["style"],
                DEFAULT_PREFERENCES["language"],
            ),
        )
        conn.commit()
    return user


def get_user_by_email(email: str) -> Optional[dict]:
    normalized_email = email.strip().lower()
    with get_db() as conn:
        row = conn.execute(
            _adapt_sql("SELECT id, name, email, password_hash FROM users WHERE email = ?"),
            (normalized_email,),
        ).fetchone()
    return dict(row) if row else None


def get_user_by_id(user_id: int) -> Optional[dict]:
    with get_db() as conn:
        row = conn.execute(
            _adapt_sql("SELECT id, name, email FROM users WHERE id = ?"),
            (user_id,),
        ).fetchone()
    return dict(row) if row else None


def get_preferences(user_id: int) -> dict:
    with get_db() as conn:
        row = conn.execute(
            _adapt_sql(
                "SELECT response_length, style, language FROM preferences WHERE user_id = ?"
            ),
            (user_id,),
        ).fetchone()
    if not row:
        return dict(DEFAULT_PREFERENCES)
    return dict(row)


def update_preferences(user_id: int, response_length: str, style: str, language: str) -> dict:
    with get_db() as conn:
        conn.execute(
            _adapt_sql(
                """
                INSERT INTO preferences (user_id, response_length, style, language, updated_at)
                VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(user_id) DO UPDATE SET
                    response_length = excluded.response_length,
                    style = excluded.style,
                    language = excluded.language,
                    updated_at = CURRENT_TIMESTAMP
                """
            ),
            (user_id, response_length, style, language),
        )
        conn.commit()
    return get_preferences(user_id)
