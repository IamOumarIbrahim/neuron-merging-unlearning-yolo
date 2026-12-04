import os
import shutil
import signal
import subprocess
import time

from nmu import paths
from queue_helpers import wait_for

REPO = paths.repo_root()
SCRIPT = REPO / "scripts" / "run_queue.sh"
INSTALL = REPO / "scripts" / "install_queue_service.sh"


def test_waits_for_disk(tmp_path):
    root = tmp_path / "not_mounted_yet"
    env = {
        **os.environ,
        "NM_DATA_ROOT": str(root),
        "NMU_WAIT_SECONDS": "1",
        "NMU_POLL_SECONDS": "1",
        "NMU_STATE_FILE": str(tmp_path / "STATE.md"),
    }
    proc = subprocess.Popen(
        ["bash", str(SCRIPT)], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, start_new_session=True,
    )  # fmt: skip
    try:
        time.sleep(3)
        assert proc.poll() is None  # still waiting, not crashed
        assert not root.exists()  # and it did not create the folder
        root.mkdir()  # the "disk" appears
        wait_for(lambda: (root / "queue" / "runner.lock").exists(), timeout=90, what="runner lock")
        assert proc.poll() is None
        log = (root / "logs" / "queue.log").read_text()
        assert "available" in log.lower()
    finally:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            _, err = proc.communicate(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            _, err = proc.communicate()
    assert err.lower().count("waiting for the data folder") == 1  # logged once, not every try


def test_script_reads_env_file_and_starts_the_runner(tmp_path):
    """With a stand-in pixi: the script reads .env, goes to the repo, runs jobqueue.py run."""
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    shutil.copy(SCRIPT, repo / "scripts" / "run_queue.sh")
    data = tmp_path / "data"
    data.mkdir()
    (repo / ".env").write_text(f'# comment\nNM_DATA_ROOT = "{data}"\n')
    home = tmp_path / "home"
    (home / ".pixi" / "bin").mkdir(parents=True)
    seen = tmp_path / "seen.txt"
    stub = home / ".pixi" / "bin" / "pixi"
    stub.write_text(f'#!/bin/sh\necho "$PWD|$*|$NM_DATA_ROOT" > {seen}\n')
    stub.chmod(0o755)
    env = {k: v for k, v in os.environ.items() if k != "NM_DATA_ROOT"}
    env["HOME"] = str(home)
    result = subprocess.run(
        ["bash", str(repo / "scripts" / "run_queue.sh")], env=env, capture_output=True,
        text=True, timeout=30, check=False,
    )  # fmt: skip
    assert result.returncode == 0, result.stderr
    cwd, args, root = seen.read_text().strip().split("|")
    assert cwd == str(repo)
    assert args == "run python scripts/jobqueue.py run"
    assert root == str(data)
    assert (data / "logs" / "queue.log").exists()


def test_service_template(tmp_path):
    out = tmp_path / "units"
    result = subprocess.run(
        ["bash", str(INSTALL), "--dir", str(out), "--no-reload"],
        capture_output=True, text=True, timeout=30, check=False,
    )  # fmt: skip
    assert result.returncode == 0, result.stderr
    unit = (out / "nmu-queue.service").read_text()
    assert f"ExecStart={REPO}/scripts/run_queue.sh" in unit
    assert "Restart=on-failure" in unit
    assert "RestartSec=60" in unit
    assert "WantedBy=default.target" in unit
    assert "@REPO@" not in unit
    # prints the enable command, does not run it
    assert "systemctl --user enable --now nmu-queue.service" in result.stdout


def test_template_file_has_placeholder():
    template = (REPO / "scripts" / "systemd" / "nmu-queue.service.in").read_text()
    assert "ExecStart=@REPO@/scripts/run_queue.sh" in template
