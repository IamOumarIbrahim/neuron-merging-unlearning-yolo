"""The runner: one job at a time, in its own process group, with retries and pause."""

from __future__ import annotations

import os
import signal
import subprocess
import time
from pathlib import Path

from nmu import paths

from . import lock, proc
from .state import PAUSE_FREE, WARN_FREE, disk_report, write_state
from .store import Job, QueueStore

MAX_ATTEMPTS = 2  # the first run plus one automatic retry
REFRESH_S = 300  # rewrite STATE.md this often while a job runs
EXIT_LOCKED = 3


def now_text() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())


def log(message: str) -> None:
    print(f"{now_text()} {message}", flush=True)


def default_store() -> QueueStore:
    """The queue on the data root. Stops with a clear error if the data disk is missing."""
    qdir = paths.data_root() / "queue"
    qdir.mkdir(exist_ok=True)
    return QueueStore(qdir / "queue.sqlite")


def default_state_path() -> Path:
    override = os.environ.get("NMU_STATE_FILE", "").strip()
    return Path(override) if override else paths.repo_root() / "results" / "STATE.md"


def expand(cmd: list[str]) -> list[str]:
    """Fill in ``{views_dir}`` just before a job starts, so no path is stored anywhere."""
    if not any("{views_dir}" in part for part in cmd):
        return list(cmd)
    views = str(paths.views_dir())
    return [part.replace("{views_dir}", views) for part in cmd]


# --- pause and resume (used by the command line, not by the runner loop) ---------------


def _running_group(store: QueueStore) -> int | None:
    for row in store.list("running"):
        if proc.is_alive(row["pid"], row["pid_start"]):
            return row["pid"]
    return None


def pause(store: QueueStore, now: bool = False, reason: str = "paused by user") -> None:
    """Start no new job. With ``now``, also freeze the running job (SIGSTOP, not a kill)."""
    (store.path.parent / lock.PAUSE_NAME).write_text(reason + "\n")
    if now:
        pid = _running_group(store)
        if pid:
            proc.signal_group(pid, signal.SIGSTOP)


def resume(store: QueueStore) -> None:
    """Remove the PAUSE file and unfreeze the running job."""
    (store.path.parent / lock.PAUSE_NAME).unlink(missing_ok=True)
    pid = _running_group(store)
    if pid:
        proc.signal_group(pid, signal.SIGCONT)


def retry(store: QueueStore, job_id: str) -> None:
    """Set a failed job back to ``waiting`` with a fresh attempt count."""
    row = store.get(job_id)
    if row["status"] != "failed":
        raise ValueError(f"Job {job_id} is {row['status']}, not failed. Nothing to retry.")
    store.mark(job_id, "waiting", attempts=0, pid=None, pid_start=None)


# --- the runner -------------------------------------------------------------------------


class Runner:
    def __init__(
        self, store: QueueStore, root: Path, state_path: Path,
        poll_s: float = 60.0, repo: Path | None = None,
    ):  # fmt: skip
        self.store = store
        self.root = Path(root)
        self.state_path = Path(state_path)
        self.poll_s = poll_s
        self.repo = repo or paths.repo_root()
        self.stop = False
        self._pause_file = store.path.parent / lock.PAUSE_NAME

    # state file
    def refresh(self) -> None:
        try:
            write_state(self.store, self.state_path)
        except OSError as err:  # a full or missing disk must not kill the runner
            log(f"Could not write the state file: {err}")

    def paused(self) -> bool:
        return self._pause_file.exists()

    # signals
    def _on_signal(self, signum, _frame) -> None:
        log(f"Got signal {signum}. Stopping after the current job is put back in the queue.")
        self.stop = True

    def run(self, exit_when_idle: bool = False) -> int:
        old = {sig: signal.signal(sig, self._on_signal) for sig in (signal.SIGTERM, signal.SIGINT)}
        try:
            return self._loop(exit_when_idle)
        finally:
            for sig, handler in old.items():
                signal.signal(sig, handler)

    def _loop(self, exit_when_idle: bool) -> int:
        for job_id in self.store.recover(reap=True):
            log(f"Job {job_id} was running when the last runner stopped. It will run again.")
        self.refresh()
        while not self.stop:
            if not self.paused() and not self._disk_ok():
                continue
            if self.paused():
                if exit_when_idle:
                    break
                self._idle()
                continue
            job = self.store.next_runnable()
            if job is None:
                if exit_when_idle:
                    break
                self._idle()
                continue
            self._run_job(job)
        self.refresh()
        return 0

    def _idle(self) -> None:
        """Wait ``poll_s`` seconds (in short steps, so a signal or a resume is seen quickly)."""
        self.refresh()
        was_paused = self.paused()
        deadline = time.monotonic() + self.poll_s
        while not self.stop and time.monotonic() < deadline:
            time.sleep(min(0.5, self.poll_s))
            if self.paused() != was_paused:
                break

    def _disk_ok(self) -> bool:
        """Warn below 15% free. Below 5% free, pause the queue and return False."""
        ok = True
        for name, share, _free, _total in disk_report(self.store.path.parent):
            if share < PAUSE_FREE:
                reason = f"{name} is below 5% free ({share * 100:.1f}%). Free space, then resume."
                log("PAUSING: " + reason)
                pause(self.store, reason=reason)
                ok = False
            elif share < WARN_FREE:
                log(f"WARNING: {name} is below 15% free ({share * 100:.1f}%).")
        if not ok:
            self.refresh()
        return ok

    def _run_job(self, job: Job) -> None:
        row = self.store.get(job.id)
        attempt = row["attempts"] + 1
        log_rel = f"logs/jobs/{job.id}.log"
        log_abs = self.root / log_rel
        log_abs.parent.mkdir(parents=True, exist_ok=True)
        # Mark it running before the process exists: a crash in between leaves a row that
        # recover() puts back, never a process the queue does not know about.
        self.store.mark(
            job.id, "running", attempts=attempt, started=time.time(), finished=None,
            pid=None, pid_start=None, log_path=log_rel,
        )  # fmt: skip
        self.refresh()
        log(f"Start {job.id} (attempt {attempt} of {MAX_ATTEMPTS}).")
        rc = self._execute(job, log_abs, attempt)
        if rc is None:  # the runner was told to stop: not the job's fault
            self.store.mark(
                job.id, "waiting", attempts=max(attempt - 1, 0), pid=None, pid_start=None
            )
            log(f"Put {job.id} back in the queue (runner stopping).")
        elif rc == 0:
            self.store.mark(job.id, "done", finished=time.time(), pid=None, pid_start=None)
            log(f"Done {job.id}.")
        else:
            final = attempt >= MAX_ATTEMPTS
            self.store.mark(
                job.id, "failed" if final else "waiting",
                finished=time.time(), pid=None, pid_start=None,
            )  # fmt: skip
            outcome = "failed for good" if final else "will retry once"
            log(f"Job {job.id} exited with code {rc}: {outcome}. Log: {log_rel}")
        self.refresh()

    def _execute(self, job: Job, log_abs: Path, attempt: int) -> int | None:
        """Run the command in its own process group. Returns the exit code, or None if stopped."""
        with open(log_abs, "ab") as out:
            out.write(f"=== {now_text()} attempt {attempt} of {MAX_ATTEMPTS}: {job.id}\n".encode())
            out.flush()
            try:
                child = subprocess.Popen(
                    expand(job.cmd), stdin=subprocess.DEVNULL, stdout=out,
                    stderr=subprocess.STDOUT, cwd=self.repo, start_new_session=True,
                )  # fmt: skip
            except OSError as err:
                out.write(f"Could not start the command: {err}\n".encode())
                return 127
            start = proc.start_time(child.pid)
            self.store.mark(job.id, "running", pid=child.pid, pid_start=start)
            self.refresh()
            last_refresh = time.monotonic()
            while True:
                try:
                    rc = child.wait(timeout=1.0)
                    break
                except subprocess.TimeoutExpired:
                    pass
                if self.stop:
                    proc.terminate_group(child.pid, start, grace_s=60)
                    child.wait()
                    return None
                if time.monotonic() - last_refresh > REFRESH_S:
                    self.refresh()
                    last_refresh = time.monotonic()
            if rc != 0:
                time.sleep(0.2)  # a stop signal sent to the whole service may arrive just now
                if self.stop:
                    return None
            return rc


def acquire_lock(store: QueueStore) -> int:
    return lock.acquire(store.path.parent)
