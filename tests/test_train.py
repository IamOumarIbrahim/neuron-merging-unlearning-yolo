import csv
import json
import os
import shutil
import signal
import subprocess
import sys
import time

import pytest

from nmu import paths
from nmu import train as nt

BLOCK = "test_m04"
FAST = {"imgsz": 320, "workers": 2}  # small and light: the GPU also drives the desktop
SKIP_DIRS = {".git", ".pixi", ".ultralytics", "__pycache__", ".pytest_cache", ".ruff_cache"}

pytestmark = [pytest.mark.slow, pytest.mark.gpu]


def repo_files() -> set[str]:
    root = paths.repo_root()
    found = set()
    for folder, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        found.update(os.path.relpath(os.path.join(folder, f), root) for f in files)
    return found


def git_status() -> str:
    return subprocess.run(
        ["git", "status", "--porcelain"],
        check=True, cwd=paths.repo_root(), capture_output=True, text=True,
    ).stdout  # fmt: skip


@pytest.fixture(scope="module")
def before_files():
    return repo_files(), git_status()


@pytest.fixture(scope="module")
def data(before_files):
    nt.smoke_views()
    return paths.views_dir() / "smoke64.yaml"


def run_dir(run_id: str):
    return paths.runs_dir() / BLOCK / run_id


@pytest.fixture(scope="module")
def smoke_run(data):
    shutil.rmtree(run_dir("v8"), ignore_errors=True)
    return nt.train("v8", "yolov8n", data, seed=0, epochs=2, block=BLOCK, **FAST)


def rows(path):
    with open(path / "results.csv") as f:
        return list(csv.DictReader(f))


def test_smoke_train(smoke_run):
    assert smoke_run == run_dir("v8")
    assert (smoke_run / "weights" / "last.pt").is_file()
    assert len(rows(smoke_run)) == 2
    metrics = json.loads((smoke_run / "metrics.json").read_text())
    assert all(isinstance(v, float) for v in metrics.values())
    assert any("mAP50" in k for k in metrics)
    assert (smoke_run / "DONE").is_file()
    log = json.loads((smoke_run / "run_log.json").read_text())
    assert log["seed"] == 0 and log["run_id"] == "v8"
    assert log["config"]["optimizer"] == "SGD" and log["config"]["epochs"] == 2
    assert log["segments"][0]["status"] == "ok" and log["wall_s_total"] > 0
    assert log["transfer"] and log["transfer"]["transferred"] > 0
    assert log["energy_kwh_total"] is None or log["energy_kwh_total"] >= 0


def test_skip_done(smoke_run, data):
    last = smoke_run / "weights" / "last.pt"
    before = (last.stat().st_mtime_ns, last.read_bytes())
    t = time.time()
    out = nt.train("v8", "yolov8n", data, seed=0, epochs=2, block=BLOCK, **FAST)
    assert out == smoke_run and time.time() - t < 5
    assert (last.stat().st_mtime_ns, last.read_bytes()) == before
    assert len(json.loads((smoke_run / "run_log.json").read_text())["segments"]) == 1


def test_finished_without_done_is_finalised(smoke_run, data):
    """A run that finished but lost its DONE file (crash at the very end) must not fail."""
    (smoke_run / "DONE").unlink()
    (smoke_run / "metrics.json").unlink()
    last = smoke_run / "weights" / "last.pt"
    before = last.read_bytes()
    nt.train("v8", "yolov8n", data, seed=0, epochs=2, block=BLOCK, **FAST)
    assert (smoke_run / "DONE").is_file() and (smoke_run / "metrics.json").is_file()
    assert last.read_bytes() == before
    assert len(rows(smoke_run)) == 2


def test_different_epochs_on_existing_run_is_error(smoke_run, data):
    (smoke_run / "DONE").unlink()
    try:
        with pytest.raises(ValueError, match="epochs"):
            nt.train("v8", "yolov8n", data, seed=0, epochs=3, block=BLOCK, **FAST)
    finally:
        (smoke_run / "DONE").write_text("ok\n")


def test_resume_after_kill(data):
    shutil.rmtree(run_dir("kill"), ignore_errors=True)
    cmd = [
        sys.executable, str(paths.repo_root() / "scripts" / "train.py"),
        "--run-id", "kill", "--model", "yolov8n", "--data", str(data), "--seed", "0",
        "--epochs", "3", "--block", BLOCK, "--imgsz", "320", "--workers", "2",
    ]  # fmt: skip
    proc = subprocess.Popen(cmd, start_new_session=True, stdout=subprocess.DEVNULL)
    csv_path = run_dir("kill") / "results.csv"
    deadline = time.time() + 300
    try:
        while time.time() < deadline:
            if csv_path.is_file() and len(csv_path.read_text().strip().splitlines()) >= 2:
                break  # header and one row
            assert proc.poll() is None, "training ended before it could be killed"
            time.sleep(0.05)
        else:
            pytest.fail("no epoch finished in 300 seconds")
    finally:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
    assert not (run_dir("kill") / "DONE").exists()
    out = nt.train("kill", "yolov8n", data, seed=0, epochs=3, block=BLOCK, **FAST)
    assert (out / "DONE").is_file()
    assert [int(float(r["epoch"])) for r in rows(out)] == [1, 2, 3]
    log = json.loads((out / "run_log.json").read_text())
    assert len(log["segments"]) == 2
    assert log["segments"][0]["status"] == "interrupted" and log["segments"][1]["status"] == "ok"
    assert log["wall_s_total"] == pytest.approx(sum(s["wall_s"] for s in log["segments"]), abs=0.1)
    assert log["segments"][0]["wall_s"] > 0


def test_yolo11n_smoke(data):
    shutil.rmtree(run_dir("v11"), ignore_errors=True)
    out = nt.train("v11", "yolo11n", data, seed=0, epochs=2, block=BLOCK, **FAST)
    assert len(rows(out)) == 2 and (out / "DONE").is_file()
    assert (out / "weights" / "last.pt").is_file() and (out / "metrics.json").is_file()


def test_nothing_in_repo(smoke_run, before_files):
    files, status = before_files
    new = repo_files() - files  # also catches files that git ignores (runs/, *.pt)
    assert not new, f"training wrote files into the repository: {sorted(new)[:10]}"
    assert git_status() == status
