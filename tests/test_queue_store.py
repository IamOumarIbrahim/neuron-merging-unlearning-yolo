import subprocess

import pytest

from nmu.queue.store import Job, QueueStore


@pytest.fixture
def store(tmp_path):
    return QueueStore(tmp_path / "queue.sqlite")


def job(job_id, priority=1, deps=(), block="X"):
    return Job(
        id=job_id, block=block, cmd=["true"], deps=list(deps), est_hours=1.0, priority=priority
    )


def dead_pid() -> int:
    proc = subprocess.Popen(["true"])
    proc.wait()
    return proc.pid


def test_add_idempotent(store):
    jobs = [job("A"), job("B"), job("C")]
    assert store.add(jobs) == 3
    assert store.add(jobs) == 0
    assert store.summary()["total"] == 3


def test_next_respects_deps_and_priority(store):
    store.add([job("A", priority=2), job("B", priority=1, deps=["A"]), job("C", priority=3)])
    order = []
    while (nxt := store.next_runnable()) is not None:
        order.append(nxt.id)
        store.mark(nxt.id, "done")
    assert order == ["A", "B", "C"]


def test_oldest_first_within_a_priority(store):
    store.add([job("first"), job("second"), job("third")])
    assert store.next_runnable().id == "first"


def test_recover_dead_running(store):
    store.add([job("A")])
    store.mark("A", "running", pid=dead_pid(), attempts=1)
    assert store.recover() == ["A"]
    assert store.get("A")["status"] == "waiting"
    assert store.get("A")["pid"] is None
    assert store.next_runnable().id == "A"


def test_recover_keeps_live_running(store):
    import os

    store.add([job("A")])
    store.mark("A", "running", pid=os.getpid())
    assert store.recover() == []
    assert store.get("A")["status"] == "running"


def test_interrupted_attempt_is_not_a_failure(store):
    store.add([job("A")])
    store.mark("A", "running", pid=dead_pid(), attempts=1)
    store.recover()
    assert store.get("A")["attempts"] == 0


def test_failed_blocks_dependents(store):
    store.add([job("A", priority=1), job("B", priority=2, deps=["A"]), job("C", priority=3)])
    store.mark("A", "failed", attempts=2)
    assert store.next_runnable().id == "C"
    store.mark("C", "done")
    assert store.next_runnable() is None


def test_missing_dependency_blocks(store):
    store.add([job("B", deps=["nope"])])
    assert store.next_runnable() is None


def test_summary_counts_and_remaining_hours(store):
    store.add([job("A"), job("B"), job("C")])
    store.mark("A", "done")
    store.mark("B", "failed")
    summary = store.summary()
    assert (summary["done"], summary["failed"], summary["waiting"]) == (1, 1, 1)
    assert summary["running"] == 0
    assert summary["remaining_hours"] == pytest.approx(1.0)


def test_job_id_must_be_a_safe_file_name():
    with pytest.raises(ValueError):
        Job(id="../evil", block="X", cmd=["true"])
