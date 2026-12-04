"""Generic job queue: one GPU job at a time, state in SQLite, survives reboots."""

from .store import Job, QueueStore

__all__ = ["Job", "QueueStore"]
