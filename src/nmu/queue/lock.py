"""One runner at a time: a lock file on the data disk.

The lock is an ``flock`` on ``runner.lock``. The system drops it when the process dies
(crash, SIGKILL, reboot), so there is never a stale lock. The file also holds the process
ID and start time of the owner, so ``status`` can say whether a runner is active.
"""

from __future__ import annotations

import fcntl
import os
from pathlib import Path

from . import proc

LOCK_NAME = "runner.lock"
PAUSE_NAME = "PAUSE"


class RunnerLocked(Exception):
    """A live runner already holds the lock."""


def _read_owner(path: Path) -> tuple[int, int | None] | None:
    try:
        parts = path.read_text().split()
        return int(parts[0]), (int(parts[1]) if len(parts) > 1 else None)
    except (OSError, ValueError, IndexError):
        return None


def acquire(qdir: Path) -> int:
    """Take the lock. Returns the open file descriptor (keep it open while running)."""
    path = qdir / LOCK_NAME
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        owner = _read_owner(path)
        who = f" (process ID {owner[0]})" if owner else ""
        raise RunnerLocked(
            f"A queue runner is already running{who}. Not starting a second one."
        ) from None
    os.ftruncate(fd, 0)
    os.write(fd, f"{os.getpid()} {proc.start_time(os.getpid())}\n".encode())
    return fd


def runner_active(qdir: Path) -> bool:
    """True if the lock file names a live process (does not touch the lock itself)."""
    owner = _read_owner(qdir / LOCK_NAME)
    return owner is not None and proc.is_alive(*owner)
