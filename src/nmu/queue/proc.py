"""Small Linux helpers: is a process alive, is it frozen, stop a process group.

A process ID alone is not enough after a reboot, because the number can be reused by
another program. So we also keep the start time of the process (from /proc) and compare.
"""

from __future__ import annotations

import os
import signal
import time
from pathlib import Path


def _fields(pid: int) -> list[str] | None:
    """Fields of /proc/<pid>/stat after the program name: [0] is the state, [19] the start."""
    try:
        raw = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return None
    return raw.rsplit(")", 1)[1].split()


def state(pid: int | None) -> str | None:
    """One-letter process state (R, S, T, Z, ...), or None if the process does not exist."""
    if not pid:
        return None
    fields = _fields(pid)
    return fields[0] if fields else None


def start_time(pid: int | None) -> int | None:
    """Start time of the process in clock ticks since boot, or None."""
    if not pid:
        return None
    fields = _fields(pid)
    return int(fields[19]) if fields else None


def is_alive(pid: int | None, start: int | None = None) -> bool:
    """True if the process exists, is not a zombie, and (if known) has the same start time."""
    if not pid:
        return False
    current = state(pid)
    if current is None or current in ("Z", "X"):
        return False
    return start is None or start_time(pid) == start


def is_frozen(pid: int | None) -> bool:
    return state(pid) in ("T", "t")


def signal_group(pid: int, sig: int) -> bool:
    """Send a signal to the process group led by ``pid``. False if there is no such group."""
    try:
        os.killpg(pid, sig)
    except (ProcessLookupError, PermissionError):
        return False
    return True


def terminate_group(pid: int, start: int | None = None, grace_s: float = 20.0) -> None:
    """Stop a job's process group: SIGTERM (and SIGCONT, in case it is frozen), then SIGKILL."""
    if not is_alive(pid, start):
        return
    signal_group(pid, signal.SIGTERM)
    signal_group(pid, signal.SIGCONT)
    deadline = time.monotonic() + grace_s
    while time.monotonic() < deadline and is_alive(pid, start):
        time.sleep(0.1)
    if is_alive(pid, start):
        signal_group(pid, signal.SIGKILL)
        signal_group(pid, signal.SIGCONT)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and is_alive(pid, start):
            time.sleep(0.1)
