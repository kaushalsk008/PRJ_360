"""
SQLite database manager for SignalSync telemetry, signal events, and run tracking.
Supports WAL mode, run_id isolation, and non-blocking read-only connections.
"""
import json
import sqlite3
import time
from typing import Any, Dict, List, Optional


class DatabaseManager:
    def __init__(self, db_path: str = "signalsync.db"):
        self.db_path = db_path
        self._init_db()

    def get_connection(self, read_only: bool = False) -> sqlite3.Connection:
        """
        Creates a connection. If read_only is True, attempts mode=ro. If -shm / WAL file
        is missing or in-flux, falls back gracefully to standard connection with WAL pragma.
        """
        if read_only:
            try:
                conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True, timeout=1.0)
                conn.row_factory = sqlite3.Row
                return conn
            except sqlite3.OperationalError:
                pass
        conn = sqlite3.connect(self.db_path, timeout=5.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            # runs registry table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    clip_name TEXT,
                    status TEXT,
                    started_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    finished_at TIMESTAMP
                )
            """)

            # lane_log table with run_id
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS lane_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT,
                    sim_time REAL,
                    frame INTEGER,
                    lane TEXT,
                    count INTEGER,
                    score REAL
                )
            """)

            # signal_events table with run_id
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS signal_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT,
                    sim_time REAL,
                    state TEXT,
                    green_lane TEXT,
                    reason TEXT
                )
            """)

            # live_status table (single row, id=1)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS live_status (
                    id INTEGER PRIMARY KEY,
                    run_id TEXT,
                    sim_time REAL,
                    frame INTEGER,
                    state TEXT,
                    green_lane TEXT,
                    next_green_lane TEXT,
                    time_left REAL,
                    lanes_json TEXT,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)

            # Schema migrations for existing databases missing run_id
            for tbl in ["lane_log", "signal_events", "live_status"]:
                cursor.execute(f"PRAGMA table_info({tbl});")
                cols = [row[1] for row in cursor.fetchall()]
                if "run_id" not in cols:
                    try:
                        cursor.execute(f"ALTER TABLE {tbl} ADD COLUMN run_id TEXT;")
                    except Exception:
                        pass

            conn.commit()

    def start_run(self, run_id: str, clip_name: str):
        """Records a new run in the runs registry."""
        with self.get_connection() as conn:
            conn.execute("""
                INSERT INTO runs (run_id, clip_name, status, started_at)
                VALUES (?, ?, 'running', CURRENT_TIMESTAMP)
                ON CONFLICT(run_id) DO UPDATE SET
                    clip_name = excluded.clip_name,
                    status = 'running'
            """, (run_id, clip_name))
            conn.commit()

    def complete_run(self, run_id: str, status: str = "finished"):
        """Marks run completion status."""
        with self.get_connection() as conn:
            conn.execute("""
                UPDATE runs
                SET status = ?, finished_at = CURRENT_TIMESTAMP
                WHERE run_id = ?
            """, (status, run_id))
            conn.commit()

    def update_live_status(
        self,
        run_id: str,
        sim_time: float,
        frame: int,
        state: str,
        green_lane: str,
        next_green_lane: Optional[str],
        time_left: float,
        lanes_data: Dict[str, dict]
    ):
        """Overwrites live_status row (id=1) with active run telemetry."""
        with self.get_connection() as conn:
            conn.execute("""
                INSERT INTO live_status (id, run_id, sim_time, frame, state, green_lane, next_green_lane, time_left, lanes_json, updated_at)
                VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(id) DO UPDATE SET
                    run_id = excluded.run_id,
                    sim_time = excluded.sim_time,
                    frame = excluded.frame,
                    state = excluded.state,
                    green_lane = excluded.green_lane,
                    next_green_lane = excluded.next_green_lane,
                    time_left = excluded.time_left,
                    lanes_json = excluded.lanes_json,
                    updated_at = CURRENT_TIMESTAMP
            """, (
                run_id,
                round(sim_time, 2),
                frame,
                state,
                green_lane,
                next_green_lane or "",
                round(time_left, 1),
                json.dumps(lanes_data)
            ))
            conn.commit()

    def log_lane_batch(self, run_id: str, rows: List[tuple]):
        """Inserts batch of lane_log records (sim_time, frame, lane, count, score)."""
        if not rows:
            return
        prep_rows = [(run_id, r[0], r[1], r[2], r[3], r[4]) for r in rows]
        with self.get_connection() as conn:
            conn.executemany("""
                INSERT INTO lane_log (run_id, sim_time, frame, lane, count, score)
                VALUES (?, ?, ?, ?, ?, ?)
            """, prep_rows)
            conn.commit()

    def log_signal_event(self, run_id: str, sim_time: float, state: str, green_lane: str, reason: str):
        """Inserts a signal state transition event with run_id."""
        with self.get_connection() as conn:
            conn.execute("""
                INSERT INTO signal_events (run_id, sim_time, state, green_lane, reason)
                VALUES (?, ?, ?, ?, ?)
            """, (run_id, round(sim_time, 2), state, green_lane, reason))
            conn.commit()

    def get_live_status(self) -> Optional[Dict[str, Any]]:
        """Reads live status using read-only connection."""
        try:
            with self.get_connection(read_only=True) as conn:
                row = conn.execute("SELECT * FROM live_status WHERE id = 1").fetchone()
                if not row:
                    return None
                return {
                    "run_id": row["run_id"],
                    "sim_time": row["sim_time"],
                    "frame": row["frame"],
                    "state": row["state"],
                    "green_lane": row["green_lane"],
                    "next_green_lane": row["next_green_lane"] or None,
                    "time_left": row["time_left"],
                    "lanes": json.loads(row["lanes_json"]) if row["lanes_json"] else {},
                    "updated_at": row["updated_at"],
                }
        except Exception:
            return None

    def get_recent_history(self, run_id: Optional[str] = None, limit: int = 200) -> List[Dict[str, Any]]:
        try:
            with self.get_connection(read_only=True) as conn:
                if not run_id:
                    # Get active run_id from live_status
                    ls = conn.execute("SELECT run_id FROM live_status WHERE id = 1").fetchone()
                    run_id = ls["run_id"] if ls else None

                if run_id:
                    rows = conn.execute("""
                        SELECT run_id, sim_time, frame, lane, count, score
                        FROM lane_log
                        WHERE run_id = ?
                        ORDER BY id DESC
                        LIMIT ?
                    """, (run_id, limit)).fetchall()
                else:
                    rows = conn.execute("""
                        SELECT run_id, sim_time, frame, lane, count, score
                        FROM lane_log
                        ORDER BY id DESC
                        LIMIT ?
                    """, (limit,)).fetchall()
                return [dict(r) for r in reversed(rows)]
        except Exception:
            return []

    def get_recent_events(self, run_id: Optional[str] = None, limit: int = 20) -> List[Dict[str, Any]]:
        try:
            with self.get_connection(read_only=True) as conn:
                if not run_id:
                    ls = conn.execute("SELECT run_id FROM live_status WHERE id = 1").fetchone()
                    run_id = ls["run_id"] if ls else None

                if run_id:
                    rows = conn.execute("""
                        SELECT id, run_id, sim_time, state, green_lane, reason
                        FROM signal_events
                        WHERE run_id = ?
                        ORDER BY id DESC
                        LIMIT ?
                    """, (run_id, limit)).fetchall()
                else:
                    rows = conn.execute("""
                        SELECT id, run_id, sim_time, state, green_lane, reason
                        FROM signal_events
                        ORDER BY id DESC
                        LIMIT ?
                    """, (limit,)).fetchall()
                return [dict(r) for r in rows]
        except Exception:
            return []
