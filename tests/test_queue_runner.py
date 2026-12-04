import os
import shutil
import signal
import socket
import sys
from collections import namedtuple

import pytest

from nmu.queue import proc
from nmu.queue.runner import Runner
from nmu.queue.state import write_state
from nmu.queue.store import Job, QueueStore
from queue_helpers import Env, wait_for


@pytest.fixture
def env(tmp_path):
    e = Env(tmp_path)
    yield e
    e.cleanup()


def lines(path):
    return path.read_text().splitlines() if path.exists() else []


def test_runs_in_order(env):
    order = env.tmp / "order.txt"
    for n, job_id in enumerate(["J1", "J2", "J3"]):
        env.add_py(
            job_id,
            f"import time; time.sleep(0.3); open({str(order)!r}, 'a').write('{job_id}\\n')",
            priority=n + 1,
        )
    result = env.cli("run", "--exit-when-idle")
    assert result.returncode == 0, result.stdout + result.stderr
    assert lines(order) == ["J1", "J2", "J3"]
    assert {env.status_of(j) for j in ("J1", "J2", "J3")} == {"done"}


def test_crash_recovery(env):
    log = env.tmp / "dummy.log"
    env.add_dummy("LONG", log, 10)
    runner = env.start_runner("--exit-when-idle")
    wait_for(lambda: env.status_of("LONG") == "running", what="job to start")
    wait_for(lambda: len(lines(log)) > 2, what="job ticks")
    os.kill(runner.pid, signal.SIGKILL)  # hard crash: the job process is orphaned
    runner.wait()

    second = env.start_runner("--exit-when-idle")
    wait_for(lambda: second.poll() is not None, timeout=60, what="second runner to finish")
    assert second.returncode == 0
    assert env.status_of("LONG") == "done"

    rows = [line.split() for line in lines(log)]
    starts = [float(r[2]) for r in rows if r[0] == "start"]
    assert len(starts) == 2
    first_run_ticks = [float(r[2]) for r in rows if r[0] == "tick" and float(r[2]) < starts[1]]
    later_ticks = [float(r[2]) for r in rows if r[0] == "tick" and float(r[2]) >= starts[1]]
    assert first_run_ticks and later_ticks
    # The orphan was stopped before the job started again: no tick of run 1 after start of run 2.
    assert [r[0] for r in rows].count("end") == 1


def test_retry_then_fail(env):
    counter = env.tmp / "count.txt"
    env.add_py(
        "BAD",
        f"import sys; open({str(counter)!r}, 'a').write('x\\n'); print('boom'); sys.exit(1)",
        priority=1,
    )
    env.add_py("GOOD", f"open({str(env.tmp / 'good.txt')!r}, 'w').write('ok')", priority=2)
    assert env.cli("run", "--exit-when-idle").returncode == 0
    assert len(lines(counter)) == 2
    row = env.store().get("BAD")
    assert row["status"] == "failed"
    assert row["attempts"] == 2
    assert (env.tmp / "good.txt").read_text() == "ok"
    assert env.status_of("GOOD") == "done"
    assert "boom" in (env.root / row["log_path"]).read_text()


def test_failing_at_once_leaves_readable_log_and_queue_goes_on(env):
    env.add("MISSING", "this-program-does-not-exist", "--data", "no_such_view.yaml", priority=1)
    env.add_py("AFTER", "pass", priority=2)
    env.add_py("DEP", "pass", priority=3, deps="MISSING")
    assert env.cli("run", "--exit-when-idle").returncode == 0
    store = env.store()
    assert store.get("MISSING")["status"] == "failed"
    assert store.get("MISSING")["attempts"] == 2
    assert store.get("AFTER")["status"] == "done"
    assert store.get("DEP")["status"] == "waiting"  # its dependency failed for good
    log = (env.root / store.get("MISSING")["log_path"]).read_text()
    assert "this-program-does-not-exist" in log
    assert log.count("attempt") >= 2


def test_views_dir_placeholder_is_expanded_at_run_time(env):
    out = env.tmp / "arg.txt"
    env.add(
        "PLACE", sys.executable, "-c",
        f"import sys; open({str(out)!r}, 'w').write(sys.argv[1])", "{views_dir}/x.yaml",
    )  # fmt: skip
    assert env.cli("run", "--exit-when-idle").returncode == 0
    expected = env.root / "datasets" / "voc" / "views" / "x.yaml"
    assert out.read_text() == str(expected)
    # the database keeps the placeholder, not the path
    assert str(env.root) not in str(env.store().get("PLACE")["cmd"])


def test_pause_resume(env):
    first = env.tmp / "first.txt"
    second = env.tmp / "second.txt"
    env.add_py(
        "P1", f"import time; time.sleep(2); open({str(first)!r}, 'w').write('1')", priority=1
    )
    env.add_py("P2", f"open({str(second)!r}, 'w').write('2')", priority=2)
    env.start_runner()
    wait_for(lambda: env.status_of("P1") == "running", what="P1 to start")
    assert env.cli("pause").returncode == 0
    wait_for(lambda: env.status_of("P1") == "done", what="P1 to finish")
    import time

    time.sleep(2.5)  # the runner checks every second: P2 must still not start
    assert env.status_of("P2") == "waiting"
    assert not second.exists()
    assert "paused" in env.state.read_text().lower()
    assert env.cli("resume").returncode == 0
    wait_for(lambda: env.status_of("P2") == "done", what="P2 after resume")


def test_pause_now_freezes_and_resume_unfreezes(env):
    log = env.tmp / "dummy.log"
    env.add_dummy("FREEZE", log, 6)
    env.start_runner()
    wait_for(lambda: env.status_of("FREEZE") == "running", what="job to start")
    pid = wait_for(lambda: env.store().get("FREEZE")["pid"], what="job pid")
    assert env.cli("pause", "--now").returncode == 0
    wait_for(lambda: proc.state(pid) == "T", what="job to freeze")
    ticks = len(lines(log))
    import time

    time.sleep(1)
    assert len(lines(log)) == ticks  # really frozen
    text = env.state.read_text().lower()
    assert "paused" in text and "frozen" in text
    status = env.cli("status")
    assert "paused" in status.stdout.lower()

    assert env.cli("resume").returncode == 0
    wait_for(lambda: proc.state(pid) != "T", what="job to unfreeze")
    wait_for(lambda: env.status_of("FREEZE") == "done", timeout=30, what="job to finish")
    assert "frozen" not in env.state.read_text().lower()


def test_single_runner(env):
    first = env.start_runner()
    wait_for(lambda: (env.qdir / "runner.lock").exists(), what="lock file")
    second = env.cli("run", "--exit-when-idle", timeout=20)
    assert second.returncode != 0
    assert "already running" in (second.stdout + second.stderr).lower()
    assert first.poll() is None  # the first runner is unharmed


def test_lock_is_released_when_runner_dies(env):
    first = env.start_runner()
    wait_for(lambda: (env.qdir / "runner.lock").exists(), what="lock file")
    os.kill(first.pid, signal.SIGKILL)
    first.wait()
    again = env.cli("run", "--exit-when-idle", timeout=20)
    assert again.returncode == 0, again.stdout + again.stderr


def test_state_md(env):
    log = env.tmp / "dummy.log"
    env.add_py("OKAY", "pass", priority=1)
    env.add_py("BROKEN", "import sys; sys.exit(3)", priority=2)
    env.add_dummy("RUNNING", log, 8, priority=3)
    env.add_py("QUEUED", "pass", priority=4)
    env.start_runner()
    wait_for(lambda: env.status_of("RUNNING") == "running", what="RUNNING to start")
    text = wait_for(
        lambda: env.state.read_text() if "logs/jobs/BROKEN.log" in env.state.read_text() else None,
        what="STATE.md",
    )
    for needle in ("BROKEN", "RUNNING", "QUEUED", "logs/jobs/BROKEN.log"):
        assert needle in text, needle
    assert "| 1 | 1 | 1 | 1 | 4 |" in text  # waiting, running, done, failed, total
    lowered = text.lower()
    for word in ("waiting", "running", "done", "failed", "free", "last update", "gpu-hours"):
        assert word in lowered, word
    assert str(env.tmp) not in text
    assert str(env.root) not in text
    assert socket.gethostname() not in text


Usage = namedtuple("Usage", "total used free")


def fake_disk(monkeypatch, free_percent):
    monkeypatch.setattr(
        shutil, "disk_usage", lambda p: Usage(1000, 1000 - free_percent * 10, free_percent * 10)
    )


def make_runner(tmp_path):
    root = tmp_path / "data"
    (root / "queue").mkdir(parents=True)
    store = QueueStore(root / "queue" / "queue.sqlite")
    state = tmp_path / "STATE.md"
    return store, Runner(store, root, state, poll_s=0.1), state


def test_disk_warning_and_pause(tmp_path, monkeypatch):
    store, runner, state = make_runner(tmp_path)
    store.add([Job("W1", "X", [sys.executable, "-c", "pass"], est_hours=0.1)])
    fake_disk(monkeypatch, 10)
    runner.run(exit_when_idle=True)
    assert store.get("W1")["status"] == "done"  # a warning does not stop the queue
    assert "warning" in state.read_text().lower()
    assert not (store.path.parent / "PAUSE").exists()

    store.add([Job("W2", "X", [sys.executable, "-c", "pass"], est_hours=0.1)])
    fake_disk(monkeypatch, 4)
    runner.run(exit_when_idle=True)
    assert store.get("W2")["status"] == "waiting"  # paused before the job started
    assert (store.path.parent / "PAUSE").exists()
    text = state.read_text().lower()
    assert "paused" in text and "5%" in text


def test_write_state_without_runner(tmp_path, monkeypatch):
    store, _, state = make_runner(tmp_path)
    fake_disk(monkeypatch, 50)
    write_state(store, state)
    assert "not running" in state.read_text().lower()
