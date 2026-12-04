import csv
import json
import shutil
import subprocess
import sys
from copy import deepcopy

import pytest
import torch
from torch import nn

from nmu import paths
from nmu import train as nt

BLOCK = "test_m04"
FAST = {"imgsz": 320, "workers": 2}
# Ultralytics steps the optimiser every nbs=64 images. A 64-image epoch would be one step, and
# with AMP the first step is skipped. nbs=4 gives 16 real steps, so the weights really move.
STEPS = {"batch": 4, "nbs": 4}

pytestmark = [pytest.mark.slow, pytest.mark.gpu]


def n_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def shrink_box_branch(model: nn.Module, cut: int = 8) -> None:
    """Crude stand-in for merging: 8 fewer hidden channels in one box-branch convolution."""
    branch = model.model[-1].cv2[0]
    first, second = branch[0], branch[1]
    keep = first.conv.out_channels - cut
    conv = nn.Conv2d(first.conv.in_channels, keep, first.conv.kernel_size, first.conv.stride,
                     first.conv.padding, bias=False)  # fmt: skip
    conv.weight.data = first.conv.weight.data[:keep].clone()
    bn = nn.BatchNorm2d(keep)
    for name in ("weight", "bias", "running_mean", "running_var"):
        getattr(bn, name).data = getattr(first.bn, name).data[:keep].clone()
    first.conv, first.bn = conv, bn
    nxt = nn.Conv2d(keep, second.conv.out_channels, second.conv.kernel_size, second.conv.stride,
                    second.conv.padding, bias=False)  # fmt: skip
    nxt.weight.data = second.conv.weight.data[:, :keep].clone()
    second.conv = nxt


@pytest.fixture(scope="module")
def data():
    return nt.smoke_views()[0]


@pytest.fixture(scope="module")
def base_run(data):
    return nt.train("mod-base", "yolov8n", data, seed=0, epochs=2, block=BLOCK, **FAST)


@pytest.fixture(scope="module")
def module_run(base_run, data):
    from ultralytics import YOLO

    shutil.rmtree(nt.run_dir(BLOCK, "mod-run"), ignore_errors=True)
    model = YOLO(base_run / "weights" / "last.pt").model.float()
    shrink_box_branch(model)
    before = n_params(model)
    first = deepcopy(model.model[0].conv.weight.detach().cpu())
    out = nt.train_module("mod-run", model, data, 0, 1, BLOCK, **STEPS, **FAST)
    return {"before": before, "first": first, "out": out, "input": model}


def test_module_keeps_architecture(module_run):
    from ultralytics import YOLO

    out = module_run["out"]
    assert n_params(out) == module_run["before"]
    assert out.model[-1].cv2[0][0].conv.out_channels == 56  # 64 - 8: not rebuilt from the YAML
    assert not torch.equal(out.model[0].conv.weight.detach().cpu(), module_run["first"])
    assert all(p.dtype == torch.float32 for p in out.parameters())
    last32 = nt.run_dir(BLOCK, "mod-run") / "weights" / "last_fp32.pt"
    reloaded = YOLO(last32).model
    assert n_params(reloaded) == module_run["before"]
    assert all(p.dtype == torch.float32 for p in reloaded.parameters())
    saved = torch.load(last32, map_location="cpu", weights_only=False)
    assert "model" in saved
    for (name, a), b in zip(out.state_dict().items(), reloaded.state_dict().values(), strict=True):
        assert torch.equal(a.cpu().float(), b.cpu().float()), name  # no FP16 rounding


def test_module_run_logged(module_run):
    folder = nt.run_dir(BLOCK, "mod-run")
    assert (folder / "DONE").is_file() and (folder / "metrics.json").is_file()
    log = json.loads((folder / "run_log.json").read_text())
    assert log["segments"][0]["status"] == "ok" and log["config"]["epochs"] == 1
    assert (folder / "results.csv").is_file()


def test_module_skip_when_done(module_run, data):
    t_before = (nt.run_dir(BLOCK, "mod-run") / "weights" / "last_fp32.pt").stat().st_mtime_ns
    out = nt.train_module("mod-run", deepcopy(module_run["input"]), data, 0, 1, BLOCK, **FAST)
    assert n_params(out) == module_run["before"]
    assert (nt.run_dir(BLOCK, "mod-run") / "weights" / "last_fp32.pt").stat().st_mtime_ns == t_before


def test_module_class_count_must_match(data, base_run):
    from ultralytics import YOLO

    model = YOLO(base_run / "weights" / "last.pt").model.float()
    model.nc = 7
    model.names = {i: str(i) for i in range(7)}
    with pytest.raises(ValueError, match="classes"):
        nt.train_module("mod-bad", model, data, 0, 1, BLOCK, **FAST)
    shutil.rmtree(nt.run_dir(BLOCK, "mod-bad"), ignore_errors=True)


def test_throughput_script(data, tmp_path):
    out_csv = tmp_path / "throughput.csv"
    cmd = [
        sys.executable, str(paths.repo_root() / "scripts" / "throughput.py"),
        "--model", "yolov8n", "--data", str(data), "--epochs", "3", "--cache", "false",
        "--batch", "16", "--out", str(out_csv), "--imgsz", "320", "--workers", "2",
    ]  # fmt: skip
    subprocess.run(cmd, check=True, capture_output=True, text=True, cwd=paths.repo_root())
    with open(out_csv, newline="") as f:
        rows = list(csv.DictReader(f))
    assert [int(r["epoch"]) for r in rows] == [2, 3]
    for r in rows:
        assert r["model"] == "yolov8n" and r["cache"] == "False" and int(r["batch"]) == 16
        assert float(r["seconds"]) > 0 and float(r["images_per_second"]) > 0
        assert float(r["peak_gpu_mem_gb"]) > 0
