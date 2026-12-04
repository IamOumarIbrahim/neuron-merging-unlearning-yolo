"""Shared helpers for the queue tests: a temporary data root, the CLI, dummy jobs."""

from __future__ import annotations

import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

from nmu import paths
from nmu.queue.store import QueueStore

QUEUE_PY = paths.repo_root() / "scripts" / "jobqueue.py"

DUMMY = """\
import sys, time
log, seconds, tag = sys.argv[1], float(sys.argv[2]), sys.argv[3]
def put(word):
    with open(log, "a") as f:
        f.write(f"{word} {tag} {time.time():.3f}\\n")
put("start")
end = time.time() + seconds
while time.time() < end:
    time.sleep(0.1)
    put("tick")
put("end")
"""


class Env:
    """A temporary data root plus the environment for ``scripts/jobqueue.py``."""

    def __init__(self, tmp_path: Path):
        self.tmp = tmp_path
        self.root = tmp_path / "data"
        self.root.mkdir()
        self.state = tmp_path / "out" / "STATE.md"
        self.env = {
            **os.environ,
            "NM_DATA_ROOT": str(self.root),
            "NMU_STATE_FILE": str(self.state),
            "NMU_POLL_SECONDS": "1",
        }
        self.dummy = tmp_path / "dummy.py"
        self.dummy.write_text(DUMMY)
        self.procs: list[subprocess.Popen] = []

    @property
    def db_path(self) -> Path:
        return self.root / "queue" / "queue.sqlite"

    @property
    def qdir(self) -> Path:
        return self.root / "queue"

    def store(self) -> QueueStore:
        return QueueStore(self.db_path)

    def status_of(self, job_id: str) -> str:
        return self.store().get(job_id)["status"]

    def cli(self, *args: str, timeout: float = 60) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, str(QUEUE_PY), *args],
            env=self.env, capture_output=True, text=True, timeout=timeout, check=False,
        )  # fmt: skip

    def add(self, job_id: str, *cmd: str, priority: int = 1, deps: str | None = None) -> None:
        args = ["add-cmd", "--id", job_id, "--block", "X", "--est-hours", "0.01"]
        args += ["--priority", str(priority)]
        if deps:
            args += ["--deps", deps]
        result = self.cli(*args, "--", *cmd)
        assert result.returncode == 0, result.stderr

    def add_dummy(self, job_id: str, log: Path, seconds: float, **kw) -> None:
        self.add(job_id, sys.executable, str(self.dummy), str(log), str(seconds), job_id, **kw)

    def add_py(self, job_id: str, code: str, **kw) -> None:
        self.add(job_id, sys.executable, "-c", code, **kw)

    def start_runner(self, *extra: str) -> subprocess.Popen:
        proc = subprocess.Popen(
            [sys.executable, str(QUEUE_PY), "run", *extra],
            env=self.env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            start_new_session=True,
        )  # fmt: skip
        self.procs.append(proc)
        return proc

    def cleanup(self) -> None:
        import signal

        for proc in self.procs:
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
        # kill any job left behind
        try:
            store = self.store()
        except sqlite3.Error:
            return
        for row in store.list("running"):
            if row["pid"]:
                try:
                    os.killpg(row["pid"], signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass


def wait_for(predicate, timeout: float = 30, what: str = "condition"):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            value = predicate()
        except (OSError, KeyError, sqlite3.Error):  # file or row not there yet
            value = None
        if value:
            return value
        time.sleep(0.1)
    raise AssertionError(f"Timed out after {timeout} s waiting for {what}.")
