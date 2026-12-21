import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

# Vercel only allows writes under /tmp
DB_PATH = Path("/tmp/anti_phishing.db" if os.environ.get("VERCEL") else "anti_phishing.db")


def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db() -> None:
    """Create database tables matching Tables 3.3 and 3.4 of Chapter 3."""
    with get_connection() as conn:
        # Table 3.4: Proposed model information table
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS model_information (
                model_id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_name TEXT NOT NULL,
                model_version TEXT NOT NULL,
                training_date DATETIME NOT NULL,
                feature_set TEXT NOT NULL,
                preprocessing_version TEXT NOT NULL,
                model_path TEXT NOT NULL
            );
            """
        )

        # Table 3.3: Proposed URL scan history table
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS url_scan_history (
                scan_id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_id INTEGER NULL,
                submitted_url TEXT NOT NULL,
                scan_started_at DATETIME NOT NULL,
                scan_completed_at DATETIME NULL,
                retrieval_status TEXT NOT NULL,
                http_status_code INTEGER NULL,
                predicted_class TEXT NULL,
                confidence_score REAL NULL,
                response_time_seconds REAL NOT NULL,
                FOREIGN KEY (model_id) REFERENCES model_information(model_id)
            );
            """
        )


def register_model(
    model_name: str,
    model_version: str,
    feature_set: str,
    preprocessing_version: str,
    model_path: str,
) -> int:
    """Insert a trained model record and return its model_id."""
    training_date = datetime.now(timezone.utc).isoformat()
    with get_connection() as conn:
        cursor = conn.execute(
            """
            INSERT INTO model_information (
                model_name, model_version, training_date,
                feature_set, preprocessing_version, model_path
            )
            VALUES (?, ?, ?, ?, ?, ?);
            """,
            (
                model_name,
                model_version,
                training_date,
                feature_set,
                preprocessing_version,
                model_path,
            ),
        )
        return cursor.lastrowid


def get_latest_model() -> dict | None:
    """Fetch the most recently registered model metadata."""
    with get_connection() as conn:
        row = conn.execute(
            "SELECT * FROM model_information ORDER BY model_id DESC LIMIT 1;"
        ).fetchone()
        return dict(row) if row else None


def log_scan(
    submitted_url: str,
    scan_started_at: str,
    scan_completed_at: str,
    retrieval_status: str,
    response_time_seconds: float,
    model_id: int | None = None,
    http_status_code: int | None = None,
    predicted_class: str | None = None,
    confidence_score: float | None = None,
) -> int:
    """Record scan metadata in url_scan_history (no raw HTML or credentials stored)."""
    with get_connection() as conn:
        cursor = conn.execute(
            """
            INSERT INTO url_scan_history (
                model_id, submitted_url, scan_started_at, scan_completed_at,
                retrieval_status, http_status_code, predicted_class,
                confidence_score, response_time_seconds
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                model_id,
                submitted_url,
                scan_started_at,
                scan_completed_at,
                retrieval_status,
                http_status_code,
                predicted_class,
                confidence_score,
                round(response_time_seconds, 4),
            ),
        )
        return cursor.lastrowid
