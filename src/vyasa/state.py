import json
import sqlite3
import threading
from dataclasses import asdict, dataclass, fields
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from vyasa.models import Repo, RepoState

_STATE_COLUMNS = [f.name for f in fields(RepoState) if f.name != "refresh_requested"]

_MIGRATIONS = [
    """
    CREATE TABLE repo_state (
        project_id INTEGER PRIMARY KEY,
        path_with_namespace TEXT NOT NULL,
        last_sha TEXT,
        skill_hash TEXT,
        model_hash TEXT,
        sections TEXT NOT NULL,
        last_full_at TEXT,
        incremental_count INTEGER NOT NULL DEFAULT 0,
        last_ingested_at TEXT,
        last_status TEXT,
        last_error TEXT,
        ov_uri TEXT,
        total_prompt_tokens INTEGER NOT NULL DEFAULT 0,
        total_completion_tokens INTEGER NOT NULL DEFAULT 0,
        total_cost_usd REAL NOT NULL DEFAULT 0
    );
    CREATE TABLE runs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        started_at TEXT NOT NULL,
        finished_at TEXT,
        total INTEGER NOT NULL DEFAULT 0,
        ingested_full INTEGER NOT NULL DEFAULT 0,
        ingested_incremental INTEGER NOT NULL DEFAULT 0,
        no_changes INTEGER NOT NULL DEFAULT 0,
        skipped INTEGER NOT NULL DEFAULT 0,
        errors INTEGER NOT NULL DEFAULT 0,
        prompt_tokens INTEGER NOT NULL DEFAULT 0,
        completion_tokens INTEGER NOT NULL DEFAULT 0,
        cost_usd REAL NOT NULL DEFAULT 0
    );
    """,
    """
    CREATE TABLE pending_jobs (
        project_id INTEGER PRIMARY KEY,
        batch_id TEXT NOT NULL,
        custom_id TEXT NOT NULL UNIQUE,
        mode TEXT NOT NULL,
        sha TEXT NOT NULL,
        from_sha TEXT,
        repo TEXT NOT NULL,
        request_body TEXT NOT NULL,
        previous_sections TEXT NOT NULL,
        languages TEXT NOT NULL,
        skill_hash TEXT NOT NULL,
        model_hash TEXT NOT NULL,
        submitted_at TEXT NOT NULL,
        status TEXT NOT NULL
    );
    ALTER TABLE runs ADD COLUMN submitted INTEGER NOT NULL DEFAULT 0;
    """,
    """
    ALTER TABLE repo_state ADD COLUMN refresh_requested INTEGER NOT NULL DEFAULT 0;
    """,
]


@dataclass(slots=True)
class PendingJob:
    project_id: int
    batch_id: str
    custom_id: str
    mode: str
    sha: str
    from_sha: str | None
    repo: Repo
    request_body: dict[str, Any]
    previous_sections: dict[str, str]
    languages: dict[str, float]
    skill_hash: str
    model_hash: str
    submitted_at: str
    status: str = "submitted"


@dataclass(slots=True)
class RunStats:
    total: int = 0
    ingested_full: int = 0
    ingested_incremental: int = 0
    no_changes: int = 0
    skipped: int = 0
    errors: int = 0
    submitted: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0


def _now() -> str:
    return datetime.now(UTC).isoformat()


class StateStore:
    def __init__(self, db_path: Path) -> None:
        db_path = Path(db_path)
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA busy_timeout=5000")
        self._migrate()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def get(self, project_id: int) -> RepoState | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM repo_state WHERE project_id = ?", (project_id,)
            ).fetchone()
        return _state_from_row(row) if row is not None else None

    def save(self, state: RepoState) -> None:
        values = asdict(state)
        values.pop("refresh_requested")
        values["sections"] = json.dumps(values["sections"])
        columns = ", ".join(_STATE_COLUMNS)
        placeholders = ", ".join("?" for _ in _STATE_COLUMNS)
        updates = ", ".join(f"{c} = excluded.{c}" for c in _STATE_COLUMNS if c != "project_id")
        sql = (
            f"INSERT INTO repo_state ({columns}) VALUES ({placeholders}) "
            f"ON CONFLICT(project_id) DO UPDATE SET {updates}"
        )
        with self._lock:
            self._conn.execute(sql, [values[c] for c in _STATE_COLUMNS])

    def all(self) -> list[RepoState]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM repo_state ORDER BY project_id").fetchall()
        return [_state_from_row(row) for row in rows]

    def delete(self, project_id: int) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM repo_state WHERE project_id = ?", (project_id,))

    def request_refresh(self, project_ids: list[int] | None = None) -> int:
        """Flag repos for a full refresh on the next cycle; None flags every tracked repo."""
        with self._lock:
            if project_ids is None:
                cursor = self._conn.execute("UPDATE repo_state SET refresh_requested = 1")
            else:
                cursor = self._conn.executemany(
                    "UPDATE repo_state SET refresh_requested = 1 WHERE project_id = ?",
                    [(pid,) for pid in project_ids],
                )
        return cursor.rowcount

    def clear_refresh(self, project_id: int) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE repo_state SET refresh_requested = 0 WHERE project_id = ?", (project_id,)
            )

    def save_pending(self, job: PendingJob) -> None:
        values = {
            "project_id": job.project_id,
            "batch_id": job.batch_id,
            "custom_id": job.custom_id,
            "mode": job.mode,
            "sha": job.sha,
            "from_sha": job.from_sha,
            "repo": json.dumps(asdict(job.repo)),
            "request_body": json.dumps(job.request_body),
            "previous_sections": json.dumps(job.previous_sections),
            "languages": json.dumps(job.languages),
            "skill_hash": job.skill_hash,
            "model_hash": job.model_hash,
            "submitted_at": job.submitted_at,
            "status": job.status,
        }
        columns = ", ".join(values)
        placeholders = ", ".join("?" for _ in values)
        updates = ", ".join(f"{c} = excluded.{c}" for c in values if c != "project_id")
        sql = (
            f"INSERT INTO pending_jobs ({columns}) VALUES ({placeholders}) "
            f"ON CONFLICT(project_id) DO UPDATE SET {updates}"
        )
        with self._lock:
            self._conn.execute(sql, list(values.values()))

    def get_pending(self, project_id: int) -> PendingJob | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM pending_jobs WHERE project_id = ?", (project_id,)
            ).fetchone()
        return _pending_from_row(row) if row is not None else None

    def pending_batches(self) -> list[PendingJob]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM pending_jobs ORDER BY submitted_at, project_id"
            ).fetchall()
        return [_pending_from_row(row) for row in rows]

    def delete_pending(self, project_id: int) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM pending_jobs WHERE project_id = ?", (project_id,))

    def start_run(self) -> int:
        with self._lock:
            cursor = self._conn.execute("INSERT INTO runs (started_at) VALUES (?)", (_now(),))
        return int(cursor.lastrowid or 0)

    def finish_run(self, run_id: int, stats: RunStats) -> None:
        values = asdict(stats)
        assignments = ", ".join(f"{column} = ?" for column in values)
        sql = f"UPDATE runs SET finished_at = ?, {assignments} WHERE id = ?"
        with self._lock:
            cursor = self._conn.execute(sql, (_now(), *values.values(), run_id))
        if cursor.rowcount == 0:
            raise ValueError(f"unknown run id: {run_id}")

    def last_runs(self, limit: int = 10) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM runs ORDER BY id DESC LIMIT ?", (max(limit, 0),)
            ).fetchall()
        return [dict(row) for row in rows]

    def _migrate(self) -> None:
        with self._lock:
            version = self._conn.execute("PRAGMA user_version").fetchone()[0]
            for target, script in enumerate(_MIGRATIONS[version:], start=version + 1):
                self._conn.executescript(script)
                self._conn.execute(f"PRAGMA user_version = {target}")


def _state_from_row(row: sqlite3.Row) -> RepoState:
    data = dict(row)
    data["sections"] = json.loads(data["sections"])
    data["refresh_requested"] = bool(data.get("refresh_requested", 0))
    return RepoState(**data)


def _pending_from_row(row: sqlite3.Row) -> PendingJob:
    data = dict(row)
    return PendingJob(
        project_id=data["project_id"],
        batch_id=data["batch_id"],
        custom_id=data["custom_id"],
        mode=data["mode"],
        sha=data["sha"],
        from_sha=data["from_sha"],
        repo=Repo(**json.loads(data["repo"])),
        request_body=json.loads(data["request_body"]),
        previous_sections=json.loads(data["previous_sections"]),
        languages=json.loads(data["languages"]),
        skill_hash=data["skill_hash"],
        model_hash=data["model_hash"],
        submitted_at=data["submitted_at"],
        status=data["status"],
    )
