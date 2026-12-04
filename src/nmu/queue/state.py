"""Render ``results/STATE.md``: the queue at a glance. No absolute paths, no host name."""

from __future__ import annotations

import os
import shutil
import time
from pathlib import Path

from nmu import paths

from . import lock, proc
from .store import QueueStore

WARN_FREE = 0.15
PAUSE_FREE = 0.05


def utc(ts: float | None) -> str:
    if ts is None:
        return "unknown"
    return time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(ts))


def free_fraction(path: Path) -> tuple[float, int, int]:
    """(free share, free bytes, total bytes) of the disk that holds ``path``."""
    total, _used, free = shutil.disk_usage(path)
    return (free / total if total else 0.0), free, total


def disk_report(qdir: Path) -> list[tuple[str, float, int, int]]:
    """(name, free share, free bytes, total bytes) for the data disk and the main disk."""
    out = []
    for name, where in (("Data disk", qdir), ("Main disk", paths.repo_root())):
        share, free, total = free_fraction(where)
        out.append((name, share, free, total))
    return out


def pause_reason(qdir: Path) -> str | None:
    """Text of the PAUSE file, or None if the queue is not paused."""
    pause = qdir / lock.PAUSE_NAME
    if not pause.exists():
        return None
    return pause.read_text().strip() or "paused"


def _gb(n: int) -> str:
    return f"{n / 1e9:.0f} GB"


def render(store: QueueStore) -> str:
    qdir = store.path.parent
    summary = store.summary()
    running = store.list("running")
    waiting = store.list("waiting")
    failed = store.list("failed")
    reason = pause_reason(qdir)
    done_ids = store.done_ids()

    out = ["# Queue state", ""]
    out.append(f"Last update: {utc(time.time())}")
    runner = "active" if lock.runner_active(qdir) else "not running"
    out.append(f"Runner: {runner}")
    out.append(f"Queue: {'PAUSED (' + reason + ')' if reason else 'running normally'}")
    out.append("")

    out += [
        "## Counts",
        "",
        "| waiting | running | done | failed | total |",
        "|---|---|---|---|---|",
    ]
    out.append(
        f"| {summary['waiting']} | {summary['running']} | {summary['done']} "
        f"| {summary['failed']} | {summary['total']} |"
    )
    out += ["", f"Remaining estimated GPU-hours: {summary['remaining_hours']:.1f}", ""]

    out += ["## Running", ""]
    if not running:
        out.append("Nothing is running.")
    for row in running:
        frozen = proc.is_frozen(row["pid"])
        started = row["started"]
        end = started + row["est_hours"] * 3600 if started else None
        line = (
            f"- `{row['id']}` (block {row['block']}), attempt {row['attempts']}, "
            f"started {utc(started)}, estimated end {utc(end)}"
        )
        if frozen:
            line += " **FROZEN (paused with SIGSTOP; `resume` continues it)**"
        out.append(line)
    out.append("")

    out += ["## Next 10 waiting jobs", ""]
    if not waiting:
        out.append("None.")
    for n, row in enumerate(waiting[:10], 1):
        line = f"{n}. `{row['id']}` (block {row['block']}, priority {row['priority']}, "
        line += f"{row['est_hours']:g} h)"
        blockers = store.blocked_by(row, done_ids)
        if blockers:
            line += f", waits for {', '.join(blockers)}"
        out.append(line)
    out.append("")

    out += ["## Failed jobs", ""]
    if not failed:
        out.append("None.")
    for row in failed:
        log = row["log_path"] or "no log"
        out.append(f"- `{row['id']}`: {row['attempts']} attempts, log `{log}` (in the data root)")
    out.append("")

    out += ["## Disk space", ""]
    warnings = []
    for name, share, free, total in disk_report(qdir):
        out.append(f"- {name}: {share * 100:.1f}% free ({_gb(free)} of {_gb(total)})")
        if share < PAUSE_FREE:
            warnings.append(f"{name} is below 5% free. The queue pauses before the next job.")
        elif share < WARN_FREE:
            warnings.append(f"{name} is below 15% free.")
    out.append("")
    for text in warnings:
        out.append(f"**WARNING: {text}**")
    if warnings:
        out.append("")
    return "\n".join(out)


def write_state(store: QueueStore, path: Path) -> None:
    """Write ``STATE.md`` in one step, so a reader never sees half a file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(render(store))
    os.replace(tmp, path)
