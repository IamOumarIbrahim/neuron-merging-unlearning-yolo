"""Settings, the tuning protocol (``nmu.unlearn.tune``) and the two scripts.

Fast tests use hand-made numbers and files in a temporary folder. The slow tests run
on the small case of ``tests/unlearn_case.py`` and write only to temporary folders.
"""

import json
import math
import subprocess
import sys

import pytest
import torch
import yaml

from nmu import paths
from nmu.unlearn import GRIDS, common, grid_hparams, jobs, resolve_hparams, tune

REPO = paths.repo_root()


def row(val_map, bad_score):
    return {"val_map": val_map, "bad_score": bad_score}


# --- settings -------------------------------------------------------------------------------


def test_grids_follow_the_spec():
    assert GRIDS["ft"] == [{"epochs": 5, "lr0": 1e-3}, {"epochs": 5, "lr0": 1e-4},
                           {"epochs": 10, "lr0": 1e-3}, {"epochs": 10, "lr0": 1e-4}]  # fmt: skip
    assert [(g["alpha"], g["epochs"]) for g in GRIDS["neggrad_plus"]] == [
        (0.9, 2), (0.9, 5), (0.99, 2), (0.99, 5)]  # fmt: skip
    assert [(g["m"], g["epochs"]) for g in GRIDS["scrub"]] == [(1, 3), (1, 5), (2, 3), (2, 5)]
    assert [(g["alpha"], g["lam"]) for g in GRIDS["ssd"]] == [(10, 0.5), (10, 1.0), (50, 0.5),
                                                              (50, 1.0)]  # fmt: skip


def test_resolve_hparams():
    assert resolve_hparams("neggrad_plus", {"alpha": 0.9, "epochs": 2}) == {
        "alpha": 0.9, "epochs": 2, "lr": 1e-3}  # fmt: skip
    assert resolve_hparams("scrub", grid_hparams("scrub", 3))["T"] == 4.0
    with pytest.raises(ValueError, match="no setting"):
        resolve_hparams("ft", {"epochs": 1, "lr0": 1e-3, "alpha": 3})
    with pytest.raises(ValueError, match="needs"):
        resolve_hparams("ssd", {"alpha": 10})
    with pytest.raises(ValueError, match="Unknown method"):
        resolve_hparams("salun", {})
    with pytest.raises(ValueError):
        grid_hparams("ft", 4)


def test_lr_schedule_and_optimizer_groups():
    assert common.lr_factor(0, 100) == 1.0
    assert common.lr_factor(99, 100) == pytest.approx(0.01)
    assert common.lr_factor(0, 1) == 1.0
    net = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3), torch.nn.BatchNorm2d(4), torch.nn.Conv2d(4, 2, 1))
    opt = common.build_optimizer(net, 1e-3)
    decay, bn, bias = opt.param_groups
    assert len(decay["params"]) == 2 and decay["weight_decay"] == 5e-4
    assert len(bn["params"]) == 1 and bn["weight_decay"] == 0
    assert len(bias["params"]) == 3 and bias["weight_decay"] == 0  # BatchNorm bias included
    assert all(g["momentum"] == 0.937 and g["nesterov"] for g in opt.param_groups)


# --- selection rule -------------------------------------------------------------------------


def test_selection_rule():
    original = 0.600
    # c1 has the lowest bad score but loses 1.5 points; c2 and c3 qualify, c3 forgets more.
    rows = [row(0.598, 0.30), row(0.585, 0.05), row(0.592, 0.20), row(0.590, 0.10)]
    assert tune.select(rows, original)[0] == 3
    # Exactly 1.0 point below still qualifies.
    rows = [row(0.600, 0.30), row(0.590, 0.10), row(0.5899, 0.01), row(0.70, 0.20)]
    assert tune.select(rows, original)[0] == 1
    # A tie on the bad score goes to the lower index.
    rows = [row(0.6, 0.2), row(0.6, 0.1), row(0.6, 0.1), row(0.6, 0.3)]
    assert tune.select(rows, original)[0] == 1
    # No setting qualifies: the best validation mAP wins, whatever its bad score.
    rows = [row(0.50, 0.01), row(0.57, 0.40), row(0.55, 0.02), row(0.40, 0.0)]
    index, rule = tune.select(rows, original)
    assert index == 1 and "none" in rule
    # A NaN validation mAP never qualifies and never wins.
    rows = [row(float("nan"), 0.0), row(0.58, 0.3), row(0.595, 0.2), row(0.3, 0.1)]
    assert tune.select(rows, original)[0] == 2


def test_config_keeps_other_methods(tmp_path):
    """Each method has its own section; writing one keeps the others."""
    path = tmp_path / "yolov8n-uniform.yaml"
    a = {"selected": "c1", "hparams": {"epochs": 5, "lr0": 1e-4}, "rows": []}
    b = {"selected": "c0", "hparams": {"alpha": 10, "lam": 0.5}, "rows": []}
    tune.write_section(path, "yolov8n", "uniform", "ft", a)
    tune.write_section(path, "yolov8n", "uniform", "ssd", b)
    cfg = yaml.safe_load(path.read_text())
    assert cfg["model"] == "yolov8n" and cfg["flip_type"] == "uniform"
    assert cfg["methods"] == {"ft": a, "ssd": b}
    assert str(paths.data_root()) not in path.read_text()


# --- choosing the settings of a run (scripts/unlearn.py) --------------------------------------


def write_selected(config_dir):
    tune.write_section(
        tune.config_path("yolov8n", "confusion", config_dir), "yolov8n", "confusion", "ft",
        {"selected": "c1", "hparams": {"epochs": 5, "lr0": 1e-4}, "rows": []},
    )  # fmt: skip


def test_selected_merge(tmp_path):
    """--selected with --hparams: the selected setting, then the --hparams keys replace values."""
    write_selected(tmp_path)
    kw = {"model_name": "yolov8n", "flip_id": "confusion_r10_s3", "config_dir": tmp_path}
    hp, label = jobs.choose_hparams("ft", selected=True, **kw)
    assert hp == {"epochs": 5, "lr0": 1e-4} and label == "selected:c1"
    hp, label = jobs.choose_hparams("ft", selected=True, override={"epochs": 1}, **kw)
    assert hp == {"epochs": 1, "lr0": 1e-4} and label == "selected:c1+override"
    hp, label = jobs.choose_hparams("ft", grid_index=2, override={"lr0": 0.5}, **kw)
    assert hp == {"epochs": 10, "lr0": 0.5} and label == "c2+override"
    hp, label = jobs.choose_hparams("ft", override={"epochs": 2, "lr0": 1e-3}, **kw)
    assert hp == {"epochs": 2, "lr0": 1e-3} and label == "custom"
    with pytest.raises(ValueError, match="exclude"):
        jobs.choose_hparams("ft", grid_index=0, selected=True, **kw)
    with pytest.raises(ValueError, match="no setting"):
        jobs.choose_hparams("ft", selected=True, override={"alpha": 1}, **kw)
    with pytest.raises(FileNotFoundError, match="unlearn_tune"):
        jobs.choose_hparams("scrub", selected=True, **kw)  # not tuned yet
    with pytest.raises(ValueError):
        jobs.choose_hparams("ft", **kw)  # nothing chosen


def test_unlearn_script_rejects_grid_and_selected():
    result = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "unlearn.py"), "--model", "x.pt", "--flip-id",
         "uniform_r05_s0", "--method", "ft", "--grid-index", "0", "--selected", "--seed", "0",
         "--run-id", "r"],
        cwd=REPO, capture_output=True, text=True, timeout=60, check=False,
    )  # fmt: skip
    assert result.returncode == 2 and "not allowed with" in result.stderr


def test_resolve_model_run_ids(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "runs_dir", lambda: tmp_path)
    run_id = "T-yolov8n-confusion_r10_s0-e100"
    weights = tmp_path / "T" / run_id / "weights"
    weights.mkdir(parents=True)
    (weights / "last.pt").write_bytes(b"x")
    with pytest.raises(RuntimeError, match="not finished"):
        jobs.resolve_model(run_id)
    (tmp_path / "T" / run_id / "DONE").write_text("ok\n")
    assert jobs.resolve_model(run_id) == (weights / "last.pt", "yolov8n")
    assert jobs.resolve_model(str(weights / "last.pt")) == (weights / "last.pt", None)
    with pytest.raises(FileNotFoundError):
        jobs.resolve_model("T-yolo11n-uniform_r05_s1-e100")
    with pytest.raises(ValueError, match="run ID"):
        jobs.resolve_model("yolov8n-something")
    assert jobs.model_name_from_run_id("T-yolo11n-clean_s1-e100") == "yolo11n"


def test_model_name_of():
    from test_unlearn_losses import random_yolov8n

    model = random_yolov8n()
    assert jobs.model_name_of(model) == "yolov8n"  # new-style YAML: its file name
    model.yaml = {"nc": 20, "depth_multiple": 0.33, "width_multiple": 0.25}  # as in yolov8n.pt
    assert jobs.model_name_of(model) == "yolov8n"
    model.yaml = {"nc": 20}
    with pytest.raises(ValueError, match="model-name"):
        jobs.model_name_of(model)


def test_eval_parts():
    assert jobs.eval_parts(None) == ("test", "forget", "control")
    assert jobs.eval_parts("ref.pt") == ("test", "forget", "control", "agreement")


# --- slow, on the small case ------------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.gpu
def test_tune_writes_config(tmp_path):
    import unlearn_case as case

    data = case.build_views()
    original = case.original_model()
    out = tune.tune(
        original, "neggrad_plus", case.FLIP, model_name="yolov8n", seed=0,
        config_dir=tmp_path / "configs", work_root=tmp_path / "work", data=data,
        val_view=case.VAL, overrides={"epochs": 1}, **case.KW,
    )  # fmt: skip
    path = tmp_path / "configs" / "yolov8n-uniform.yaml"
    assert path.is_file()
    cfg = yaml.safe_load(path.read_text())
    sec = cfg["methods"]["neggrad_plus"]
    assert sec == out
    assert len(sec["rows"]) == 4 and [r["setting"] for r in sec["rows"]] == ["c0", "c1", "c2", "c3"]
    assert sec["selected"] in {"c0", "c1", "c2", "c3"}
    chosen = sec["rows"][int(sec["selected"][1:])]
    assert sec["hparams"] == chosen["hparams"] and chosen["hparams"]["epochs"] == 1
    assert sec["tuned_on"] == case.FLIP and sec["overrides"] == {"epochs": 1}
    for r in sec["rows"]:
        assert 0 <= r["val_map"] <= 1 and 0 <= r["bad_score"] <= 1 and r["wall_s"] > 0
    rows = [{"val_map": r["val_map"], "bad_score": r["bad_score"]} for r in sec["rows"]]
    assert tune.select(rows, sec["original_val_map"])[0] == int(sec["selected"][1:])
    text = path.read_text()
    assert str(paths.data_root()) not in text and str(tmp_path) not in text

    # A second call finds the section and does nothing.
    stamp = path.stat().st_mtime_ns
    again = tune.tune(
        original, "neggrad_plus", case.FLIP, model_name="yolov8n", seed=0,
        config_dir=tmp_path / "configs", work_root=tmp_path / "work", data=data,
        val_view=case.VAL, overrides={"epochs": 1}, **case.KW,
    )  # fmt: skip
    assert again == out and path.stat().st_mtime_ns == stamp


@pytest.mark.slow
@pytest.mark.gpu
def test_unlearn_script(tmp_path):
    import unlearn_case as case

    data = case.build_views()
    original = case.original_model()
    args = [
        sys.executable, str(REPO / "scripts" / "unlearn.py"), "--model", str(original),
        "--flip-id", case.FLIP, "--method", "ssd", "--grid-index", "0", "--seed", "0",
        "--run-id", "m07-script", "--out-root", str(tmp_path), "--model-name", "yolov8n",
        "--data", json.dumps({"retain_view": data.retain_view, "forget_view": data.forget_view,
                              "train_view": data.train_view, "imgsz": data.imgsz}),
        "--limit", "8", "--batch", "16", "--workers", "2",
    ]  # fmt: skip
    result = subprocess.run(args, cwd=REPO, capture_output=True, text=True, timeout=1200,
                            check=False)  # fmt: skip
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-3000:]
    folder = tmp_path / "m07-script"
    for name in ("model.pt", "run_log.json", "metrics.json", "unlearn.json", "DONE",
                 "test_stats.npz", "boxes.npz"):  # fmt: skip
        assert (folder / name).is_file(), name
    metrics = json.loads((folder / "metrics.json").read_text())
    assert metrics["method"] == "ssd" and metrics["setting"] == "c0" and metrics["evaluated"]
    assert metrics["hparams"]["alpha"] == 10 and metrics["n_dampened"] > 0
    assert metrics["wall_s"] > 0 and metrics["energy_kwh"] >= 0
    for key in ("test_map", "forget_blp", "mem_auc"):
        assert key in metrics and not math.isnan(metrics[key]), key
    log = json.loads((folder / "run_log.json").read_text())
    assert log["segments"][-1]["status"] == "ok"

    from ultralytics import YOLO

    yolo = YOLO(folder / "model.pt")
    assert all(p.dtype == torch.float32 for p in yolo.model.parameters())
    assert yolo.model.nc == 20

    # The queue may run a job twice: the second run exits at once.
    again = subprocess.run(args, cwd=REPO, capture_output=True, text=True, timeout=300,
                           check=False)  # fmt: skip
    assert again.returncode == 0 and "already done" in again.stdout
    assert json.loads((folder / "metrics.json").read_text()) == metrics
