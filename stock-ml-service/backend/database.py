import sqlite3
from pathlib import Path
from typing import Any


BASE_DIR = Path(__file__).resolve().parent
DB_PATH = Path(__file__).resolve().parents[1] / "data" / "stock_service.sqlite3"


def get_connection() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with get_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS price_requests (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                symbol TEXT NOT NULL,
                interval TEXT NOT NULL,
                close REAL,
                close_date TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS candidate_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                horizon_days INTEGER NOT NULL,
                threshold REAL NOT NULL,
                tickers TEXT NOT NULL,
                model_name TEXT NOT NULL,
                model_version TEXT
            )
            """
        )
        _add_column_if_missing(conn, "candidate_runs", "model_version", "TEXT")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS model_training_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                model_version TEXT NOT NULL,
                model_name TEXT NOT NULL,
                horizon_days INTEGER NOT NULL,
                threshold REAL NOT NULL,
                tickers TEXT NOT NULL,
                period TEXT NOT NULL,
                trained_samples INTEGER NOT NULL,
                artifact_path TEXT NOT NULL,
                validation_metrics TEXT
            )
            """
        )
        _add_column_if_missing(conn, "model_training_runs", "validation_metrics", "TEXT")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS candidates (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id INTEGER NOT NULL,
                side TEXT NOT NULL,
                rank INTEGER NOT NULL,
                symbol TEXT NOT NULL,
                probability REAL NOT NULL,
                last_close REAL,
                features TEXT NOT NULL,
                FOREIGN KEY(run_id) REFERENCES candidate_runs(id)
            )
            """
        )


def _add_column_if_missing(conn: sqlite3.Connection, table: str, column: str, column_type: str) -> None:
    columns = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}
    if column not in columns:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {column_type}")


def save_price_request(symbol: str, interval: str, close: float | None, close_date: str | None) -> None:
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO price_requests (symbol, interval, close, close_date)
            VALUES (?, ?, ?, ?)
            """,
            (symbol, interval, close, close_date),
        )


def create_candidate_run(
    horizon_days: int,
    threshold: float,
    tickers: str,
    model_name: str,
    model_version: str,
) -> int:
    with get_connection() as conn:
        cursor = conn.execute(
            """
            INSERT INTO candidate_runs (horizon_days, threshold, tickers, model_name, model_version)
            VALUES (?, ?, ?, ?, ?)
            """,
            (horizon_days, threshold, tickers, model_name, model_version),
        )
        return int(cursor.lastrowid)


def save_model_training_run(
    model_version: str,
    model_name: str,
    horizon_days: int,
    threshold: float,
    tickers: str,
    period: str,
    trained_samples: int,
    artifact_path: str,
    validation_metrics: str,
) -> None:
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO model_training_runs (
                model_version, model_name, horizon_days, threshold, tickers,
                period, trained_samples, artifact_path, validation_metrics
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                model_version,
                model_name,
                horizon_days,
                threshold,
                tickers,
                period,
                trained_samples,
                artifact_path,
                validation_metrics,
            ),
        )


def save_candidates(run_id: int, side: str, rows: list[dict[str, Any]]) -> None:
    with get_connection() as conn:
        conn.executemany(
            """
            INSERT INTO candidates (run_id, side, rank, symbol, probability, last_close, features)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    run_id,
                    side,
                    row["rank"],
                    row["symbol"],
                    row["probability"],
                    row.get("last_close"),
                    row["features_json"],
                )
                for row in rows
            ],
        )


def recent_price_requests(limit: int = 20) -> list[dict[str, Any]]:
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT id, created_at, symbol, interval, close, close_date
            FROM price_requests
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [dict(row) for row in rows]


def recent_candidate_runs(limit: int = 10) -> list[dict[str, Any]]:
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT id, created_at, horizon_days, threshold, tickers, model_name, model_version
            FROM candidate_runs
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [dict(row) for row in rows]


def recent_model_training_runs(limit: int = 10) -> list[dict[str, Any]]:
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT id, created_at, model_version, model_name, horizon_days, threshold,
                   tickers, period, trained_samples, artifact_path, validation_metrics
            FROM model_training_runs
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [dict(row) for row in rows]
