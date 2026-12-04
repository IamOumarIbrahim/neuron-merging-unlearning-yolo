"""The queue database: jobs, their state, and the rules for picking the next job."""

from __future__ import annotations

import json
import re
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import proc

STATUSES = ("waiting", "running", "done", "failed")
_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_MUTABLE = {"attempts", "pid", "pid_start", "started", "finished", "log_path"}

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id        TEXT PRIMARY KEY,
    block     TEXT NOT NULL,
    cmd       TEXT NOT NULL,
    deps      TEXT NOT NULL,
    est_hours REAL NOT NULL,
    priority  INTEGER NOT NULL,
    status    TEXT NOT NULL DEFAULT 'waiting',
    attempts  INTEGER NOT NULL DEFAULT 0,
    pid       INTEGER,
    pid_start INTEGER,
    started   REAL,
    finished  REAL,
    log_path  TEXT,
    added     REAL NOT NULL
)
"""


@dataclass
class Job:
    """A shell command plus metadata. The queue does not know what the command does."""

    id: str
    block: str
    cmd: list[str]
    deps: list[str] = field(default_factory=list)
    est_hours: float = 1.0
    priority: int = 5  # lower runs first

    def __post_init__(self) -> None:
        if not _SAFE_ID.match(self.id):
            raise ValueError(
                f"Bad job id {self.id!r}: use letters, digits, '.', '_' and '-' only "
                "(the id is also the log file name)."
            )
        if not self.cmd:
            raise ValueError(f"Job {self.id} has an empty command.")


def _to_job(row: sqlite3.Row) -> Job:
    return Job(
        id=row["id"],
        block=row["block"],
        cmd=json.loads(row["cmd"]),
        deps=json.loads(row["deps"]),
        est_hours=row["est_hours"],
        priority=row["priority"],
    )


class QueueStore:
    """SQLite file with one table, ``jobs``. Safe to use from several processes."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._db = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        self._db.execute(SCHEMA)

    def close(self) -> None:
        self._db.close()

    # --- writing ---------------------------------------------------------

    def add(self, jobs: list[Job]) -> int:
        """Add jobs. IDs that already exist are skipped. Returns the number added."""
        now = time.time()
        added = 0
        self._db.execute("BEGIN IMMEDIATE")
        try:
            for j in jobs:
                cur = self._db.execute(
                    "INSERT OR IGNORE INTO jobs (id, block, cmd, deps, est_hours, priority, added)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (j.id, j.block, json.dumps(j.cmd), json.dumps(j.deps), j.est_hours,
                     j.priority, now),
                )  # fmt: skip
                added += cur.rowcount
            self._db.execute("COMMIT")
        except BaseException:
            self._db.execute("ROLLBACK")
            raise
        return added

    def mark(self, job_id: str, status: str, **fields) -> None:
        """Set the status and any of: attempts, pid, pid_start, started, finished, log_path."""
        if status not in STATUSES:
            raise ValueError(f"Unknown status {status!r}. Use one of {STATUSES}.")
        unknown = set(fields) - _MUTABLE
        if unknown:
            raise ValueError(f"Cannot set {sorted(unknown)}. Allowed: {sorted(_MUTABLE)}.")
        columns = ", ".join(f"{name} = ?" for name in ["status", *fields])
        cur = self._db.execute(
            f"UPDATE jobs SET {columns} WHERE id = ?", [status, *fields.values(), job_id]
        )
        if cur.rowcount == 0:
            raise KeyError(f"No job with id {job_id!r}.")

    def recover(self, reap: bool = False) -> list[str]:
        """Put ``running`` jobs whose process is gone back to ``waiting``. Returns their IDs.

        An interrupted attempt is not a failure, so it is not counted. With ``reap=True`` a
        job whose process is still alive is stopped first. Use that only while holding the
        runner lock: then no live runner can own that process, so it is an orphan.
        """
        recovered = []
        for row in self.list("running"):
            alive = proc.is_alive(row["pid"], row["pid_start"])
            if alive and not reap:
                continue
            if alive:
                proc.terminate_group(row["pid"], row["pid_start"])
            self.mark(
                row["id"], "waiting", pid=None, pid_start=None,
                attempts=max(row["attempts"] - 1, 0),
            )  # fmt: skip
            recovered.append(row["id"])
        return recovered

    # --- reading ---------------------------------------------------------

    def get(self, job_id: str) -> dict:
        row = self._db.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        if row is None:
            raise KeyError(f"No job with id {job_id!r}.")
        return dict(row)

    def list(self, status: str | None = None) -> list[dict]:
        """Rows (as dicts) in run order: priority, then oldest first."""
        sql = "SELECT * FROM jobs"
        args: tuple = ()
        if status is not None:
            sql += " WHERE status = ?"
            args = (status,)
        sql += " ORDER BY priority, added, rowid"
        return [dict(r) for r in self._db.execute(sql, args)]

    def done_ids(self) -> set[str]:
        return {r["id"] for r in self._db.execute("SELECT id FROM jobs WHERE status = 'done'")}

    def blocked_by(self, row: dict, done: set[str] | None = None) -> list[str]:
        """Dependencies of this job that are not done yet."""
        done = self.done_ids() if done is None else done
        return [d for d in json.loads(row["deps"]) if d not in done]

    def next_runnable(self) -> Job | None:
        """Waiting job with all dependencies done: lowest priority number, then oldest."""
        done = self.done_ids()
        for row in self.list("waiting"):
            if not self.blocked_by(row, done):
                return _to_job(self._db.execute(
                    "SELECT * FROM jobs WHERE id = ?", (row["id"],)).fetchone())  # fmt: skip
        return None

    def summary(self) -> dict:
        """Counts per status, the total, and the remaining estimated GPU-hours."""
        out = {status: 0 for status in STATUSES}
        remaining = 0.0
        now = time.time()
        for row in self.list():
            out[row["status"]] += 1
            if row["status"] == "waiting":
                remaining += row["est_hours"]
            elif row["status"] == "running":
                elapsed_h = (now - (row["started"] or now)) / 3600
                remaining += max(row["est_hours"] - elapsed_h, 0.0)
        out["total"] = sum(out[s] for s in STATUSES)
        out["remaining_hours"] = round(remaining, 2)
        return out
