import json
import subprocess
import time

import pytest
import yaml

from nmu import paths, runlog

RECIPE = {
    "epochs": 100,
    "imgsz": 640,
    "batch": 16,
    "workers": 8,
    "optimizer": "SGD",
    "lr0": 0.01,
    "lrf": 0.01,
    "momentum": 0.937,
    "weight_decay": 0.0005,
    "warmup_epochs": 3.0,
    "close_mosaic": 10,
    "amp": True,
    "deterministic": True,
    "cache": False,
    "plots": False,
    "val": True,
}

FIELDS = [
    "run_id", "config", "seed", "git_commit", "git_dirty", "gpu_name", "driver_version",
    "cuda_version", "torch_version", "ultralytics_version", "nmu_version", "python_version",
    "segments", "wall_s_total", "energy_kwh_total", "transfer",
]  # fmt: skip


def test_recipe_values():
    from nmu.train import load_recipe

    assert load_recipe() == RECIPE


def _read(run_dir):
    return json.loads((run_dir / "run_log.json").read_text())


def test_runlog_fields(tmp_path):
    cfg = {"run_id": "r1", "seed": 3, "lr0": 0.01}
    with runlog.RunLog(tmp_path, cfg):
        time.sleep(1.0)
    log = _read(tmp_path)
    for key in FIELDS:
        assert key in log, key
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        check=True,
        cwd=paths.repo_root(),
        capture_output=True,
        text=True,
    ).stdout.strip()
    assert log["git_commit"] == head
    assert isinstance(log["git_dirty"], bool)
    assert log["run_id"] == "r1" and log["seed"] == 3 and log["config"] == cfg
    assert 0.9 <= log["wall_s_total"] <= 5
    (seg,) = log["segments"]
    assert seg["status"] == "ok"
    assert {"start", "end", "wall_s", "energy_kwh", "status"} <= set(seg)


def test_runlog_no_private_info(tmp_path):
    import os
    import socket

    with runlog.RunLog(tmp_path, {"run_id": "r"}):
        pass
    text = (tmp_path / "run_log.json").read_text()
    assert socket.gethostname() not in text
    assert os.path.expanduser("~") not in text


def test_runlog_segments(tmp_path):
    with runlog.RunLog(tmp_path, {"run_id": "r"}):
        time.sleep(0.5)
    with runlog.RunLog(tmp_path, {"run_id": "r"}):
        time.sleep(0.5)
    log = _read(tmp_path)
    assert len(log["segments"]) == 2
    assert log["wall_s_total"] == pytest.approx(sum(s["wall_s"] for s in log["segments"]), abs=0.01)
    assert log["wall_s_total"] >= 0.9


def test_runlog_failed_segment(tmp_path):
    with pytest.raises(RuntimeError), runlog.RunLog(tmp_path, {"run_id": "r"}):
        raise RuntimeError("boom")
    log = _read(tmp_path)
    assert log["segments"][0]["status"] == "failed"


def test_runlog_transfer(tmp_path):
    from ultralytics.utils import LOGGER

    with runlog.RunLog(tmp_path, {"run_id": "r"}):
        LOGGER.info("Transferred 319/355 items from pretrained weights")
    assert _read(tmp_path)["transfer"] == {"transferred": 319, "total": 355}


@pytest.mark.gpu
def test_energy_positive(tmp_path):
    import torch

    x = torch.randn(4096, 4096, device="cuda")
    with runlog.RunLog(tmp_path, {"run_id": "r"}):
        end = time.time() + 5
        while time.time() < end:
            for _ in range(20):
                x = (x @ x).tanh()
            torch.cuda.synchronize()
    assert _read(tmp_path)["energy_kwh_total"] > 0


def test_energy_fallback(tmp_path, monkeypatch):
    monkeypatch.setattr(runlog, "gpu_energy_counter", lambda: None)
    monkeypatch.setattr(runlog, "_gpu_power_w", lambda: 100.0)
    with runlog.RunLog(tmp_path, {"run_id": "r"}):
        time.sleep(2.2)
    e = _read(tmp_path)["energy_kwh_total"]
    assert e >= 0
    assert e == pytest.approx(100.0 * 2.2 / 3.6e6, rel=0.5)


def test_energy_counter_wrap_not_negative(tmp_path, monkeypatch):
    calls = []

    def counter():  # first read 5.0, later reads 1.0: the counter went down (wrap or reset)
        calls.append(1)
        return 5.0 if len(calls) == 1 else 1.0

    monkeypatch.setattr(runlog, "gpu_energy_counter", counter)
    monkeypatch.setattr(runlog, "_gpu_power_w", lambda: 50.0)
    with runlog.RunLog(tmp_path, {"run_id": "r"}):
        time.sleep(1.2)
    e = _read(tmp_path)["energy_kwh_total"]
    assert e is not None and e >= 0  # falls back to the power samples
    assert e == pytest.approx(50.0 * 1.2 / 3.6e6, rel=0.6)


def test_recipe_file_is_plain_yaml():
    text = (paths.repo_root() / "configs" / "recipe.yaml").read_text()
    assert yaml.safe_load(text)["optimizer"] == "SGD"
