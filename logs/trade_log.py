"""
Logs every suggestion the agent makes and the outcome you record for
it. This is the entire "learning loop" for now — deliberately simple
(a scored win-rate per strategy) rather than jumping straight to RL,
which needs far more data than an early intraday agent will have.
"""

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone

DB_PATH = "logs/trade_log.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS suggestions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    symbol TEXT NOT NULL,
    strategy TEXT NOT NULL,
    side TEXT NOT NULL,
    entry REAL NOT NULL,
    stop_loss REAL NOT NULL,
    target REAL NOT NULL,
    reasoning TEXT,
    outcome TEXT DEFAULT 'pending'
);
"""


@contextmanager
def _connect(db_path: str = DB_PATH):
    conn = sqlite3.connect(db_path)
    conn.execute(SCHEMA)
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def log_suggestion(symbol: str, signal, reasoning: str = "", db_path: str = DB_PATH) -> int:
    with _connect(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO suggestions (created_at, symbol, strategy, side, entry, stop_loss, target, reasoning) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (datetime.now(timezone.utc).isoformat(), symbol, signal.strategy, signal.side,
             signal.entry, signal.stop_loss, signal.target, reasoning),
        )
        return cur.lastrowid


def log_outcome(suggestion_id: int, result: str, db_path: str = DB_PATH) -> None:
    """result should be one of: target_hit, sl_hit, time_exit, skipped"""
    valid = {"target_hit", "sl_hit", "time_exit", "skipped"}
    if result not in valid:
        raise ValueError(f"result must be one of {valid}")
    with _connect(db_path) as conn:
        conn.execute("UPDATE suggestions SET outcome = ? WHERE id = ?", (result, suggestion_id))


def strategy_stats(db_path: str = DB_PATH) -> "pd.DataFrame":
    import pandas as pd
    with _connect(db_path) as conn:
        df = pd.read_sql(
            "SELECT strategy, outcome, COUNT(*) as n FROM suggestions GROUP BY strategy, outcome", conn
        )
    if df.empty:
        return df
    pivot = df.pivot(index="strategy", columns="outcome", values="n").fillna(0)
    for col in ["target_hit", "sl_hit", "time_exit", "skipped"]:
        if col not in pivot.columns:
            pivot[col] = 0
    import numpy as np
    decided = (pivot["target_hit"] + pivot["sl_hit"]).astype("float64").replace(0, np.nan)
    pivot["win_rate"] = (pivot["target_hit"] / decided).round(2)
    return pivot.reset_index()
