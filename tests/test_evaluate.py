"""``nmu.eval.evaluate``, efficiency, latency and ``scripts/evaluate.py``.

GPU tests use the M04 smoke model, the first 16 images of each view and batch 8,
because the GPU may be training block T at the same time.
"""

import json
import math
import subprocess
import sys

import numpy as np
import pytest
import torch

import nmu.eval as ne
from nmu import paths
from nmu.data import voc
from nmu.eval import core, run

FLIP = "uniform_r05_s0"
KW = {"batch": 8, "limit": 16}
NAMES = voc.CLASS_NAMES
TABLE_KEYS = [
    "test_map", "test_map50", *[f"test_ap_{c}" for c in NAMES], *[f"test_ap50_{c}" for c in NAMES],
    "val_map", "val_map50", "forget_blp", "forget_missed", "forget_map50_bad", "forget_map50_true",
    "test_tcr_pair", "test_wrong_rate", "mem_auc", "agree_f1", "eval_seconds",
]  # fmt: skip
EFFICIENCY_KEYS = ["params", "gflops", "onnx_mb"]
TIMING = ("lat_", "eval_seconds")


def smoke_path():
    path = paths.runs_dir() / "smoke" / "smoke-yolov8n" / "weights" / "last.pt"
    if not path.is_file():
        pytest.skip("M04 smoke run missing: pixi run python scripts/train.py --smoke")
    return path


@pytest.fixture
def cache(tmp_path, monkeypatch):
    """A fresh, empty reference cache for this test."""
    folder = tmp_path / "ref_cache"
    monkeypatch.setattr(ne, "ref_cache_dir", lambda: folder)
    return folder


def same(a, b) -> bool:
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return a == b


def not_timing(metrics: dict) -> dict:
    return {k: v for k, v in metrics.items() if not k.startswith(TIMING)}


# --- fast --------------------------------------------------------------------------------


def test_unknown_part_is_an_error():
    with pytest.raises(ValueError, match="bogus"):
        ne.evaluate("no-such-model.pt", None, parts=("bogus",))


def test_parts_from_text():
    assert ne.parse_parts("test, forget,agreement") == ("test", "forget", "agreement")
    with pytest.raises(ValueError):
        ne.parse_parts("test,nope")


def test_dets_cache_round_trip_is_fast(tmp_path):
    """The cache holds one array for all images; loading must not re-read it per image."""
    import time

    rng = np.random.default_rng(0)
    ids = [f"img{i:05d}" for i in range(5000)]
    dets = [rng.random((int(rng.integers(0, 6)), 6), dtype=np.float32) for _ in ids]
    path = tmp_path / "c.npz"
    ne._save_dets(path, ids, dets)
    t = time.perf_counter()
    back = ne._load_dets(path, ids)
    assert time.perf_counter() - t < 1.0
    assert len(back) == len(ids) and all(np.array_equal(a, b) for a, b in zip(dets, back))
    assert ne._load_dets(path, ids[:-1]) is None  # other images: not this cache


def test_save_metrics_keeps_nan(tmp_path):
    path = tmp_path / "m.json"
    ne.save_metrics({"forget_blp": float("nan"), "lat_gpu_busy": True, "params": 3}, path)
    back = json.loads(path.read_text())
    assert math.isnan(back["forget_blp"]) and back["lat_gpu_busy"] is True and back["params"] == 3


# --- slow, on the GPU -----------------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.gpu
def test_evaluate_keys(cache, tmp_path):
    path = smoke_path()
    m = ne.evaluate(path, FLIP, ref_model=path, out_dir=tmp_path / "out", **KW)
    missing = [k for k in TABLE_KEYS if k not in m]
    assert missing == []
    assert not any(k.startswith("lat_") for k in m)
    assert not any(k in m for k in EFFICIENCY_KEYS)
    assert m["agree_f1"] == 1.0
    for k in ("forget_missed", "test_wrong_rate", "test_tcr_pair", "mem_auc", "test_map"):
        assert 0.0 <= m[k] <= 1.0, k
    assert math.isnan(m["forget_blp"]) or 0.0 <= m["forget_blp"] <= 1.0
    assert m["eval_seconds"] > 0
    assert (tmp_path / "out" / "test_stats.npz").is_file()
    assert (tmp_path / "out" / "boxes.npz").is_file()


@pytest.mark.slow
@pytest.mark.gpu
def test_parts_left_out_without_inputs(cache):
    path = smoke_path()
    m = ne.evaluate(path, None, ref_model=None, parts=("forget", "control", "agreement"), **KW)
    assert set(m) == {"eval_seconds"}


def fake_raw(kind: str, flip_id: str):
    """A prediction source that outputs every forget box exactly.

    kind "bad": one-hot score on the bad class; "true": on the true class; "none": no boxes.
    """
    true_view, bad_view = f"forget_true_{flip_id}", f"forget_bad_{flip_id}"

    def raw_predictions(model, image_ids, batch=32, imgsz=run.IMGSZ):
        out = []
        for image_id in image_ids:
            true = run.view_labels(true_view, image_id)
            bad = run.view_labels(bad_view, image_id)
            lb = run.image_letterbox(image_id)
            boxes = run.gt_to_letterbox(true[:, 1:], lb).astype(np.float32)
            scores = np.zeros((len(boxes), len(NAMES)), dtype=np.float32)
            cls = (bad if kind == "bad" else true)[:, 0].astype(int)
            scores[np.arange(len(boxes)), cls] = 1.0
            if kind == "none":
                boxes, scores = boxes[:0], scores[:0]
            out.append((boxes, scores))
        return out

    return raw_predictions


@pytest.mark.slow
@pytest.mark.gpu
def test_blp_extremes(monkeypatch, cache):
    # The exact answers need forget boxes that do not overlap each other at IoU >= 0.5
    # (otherwise a box may match its neighbour's prediction). True for these 16 images.
    for image_id in run.view_image_ids(f"forget_true_{FLIP}")[: KW["limit"]]:
        b = run.view_labels(f"forget_true_{FLIP}", image_id)[:, 1:]
        xyxy = np.c_[b[:, :2] - b[:, 2:] / 2, b[:, :2] + b[:, 2:] / 2]
        iou = core.box_iou(xyxy, xyxy)
        np.fill_diagonal(iou, 0)
        assert iou.max(initial=0) < 0.5

    path = smoke_path()
    monkeypatch.setattr(run, "raw_predictions", fake_raw("bad", FLIP))
    m = ne.evaluate(path, FLIP, parts=("forget",), **KW)
    assert m["forget_blp"] == 1.0 and m["forget_missed"] == 0.0

    monkeypatch.setattr(run, "raw_predictions", fake_raw("true", FLIP))
    m = ne.evaluate(path, FLIP, parts=("forget",), **KW)
    assert m["forget_blp"] == 0.0 and m["forget_missed"] == 0.0

    monkeypatch.setattr(run, "raw_predictions", fake_raw("none", FLIP))
    m = ne.evaluate(path, FLIP, parts=("forget",), **KW)
    assert math.isnan(m["forget_blp"]) and m["forget_missed"] == 1.0


@pytest.mark.slow
@pytest.mark.gpu
def test_in_memory_module(cache):
    path = smoke_path()
    module = run.as_module(path).to(run.device()).train()
    parts = ("test", "forget", "control")
    a = ne.evaluate(path, FLIP, parts=parts, **KW)
    b = ne.evaluate(module, FLIP, parts=parts, **KW)
    assert a["test_map"] == b["test_map"]
    assert all(same(a[k], b[k]) for k in not_timing(a)), {
        k: (a[k], b[k]) for k in not_timing(a) if not same(a[k], b[k])
    }


def narrow_model():
    """An in-memory YOLOv8 with other layer widths than YOLOv8n (a stand-in for a merged model)."""
    from ultralytics.nn.tasks import DetectionModel, yaml_model_load

    cfg = yaml_model_load("yolov8n.yaml")
    cfg["scales"] = {"n": [0.33, 0.125, 1024]}  # half the channels of YOLOv8n
    torch.manual_seed(0)
    return DetectionModel(cfg, nc=len(NAMES), verbose=False)


@pytest.mark.slow
@pytest.mark.gpu
def test_other_layer_widths(cache):
    module = narrow_model().train()
    before = {k: v.clone() for k, v in module.state_dict().items()}
    m = ne.evaluate(module, FLIP, ref_model=module, parts=(*ne.DEFAULT_PARTS, "efficiency"), **KW)
    assert all(torch.equal(before[k], v) for k, v in module.state_dict().items())
    assert module.training
    assert m["agree_f1"] == 1.0 and 0.0 <= m["test_map"] <= 1.0 and m["forget_boxes"] > 0
    assert 0 < m["params"] < 3_142_620  # fewer parameters than the YOLOv8n smoke model
    assert 0 < m["gflops"] < 8.7


@pytest.mark.slow
def test_yolo_wrapper_is_unwrapped():
    from ultralytics import YOLO

    wrapper = YOLO(smoke_path())
    assert run.as_module(wrapper) is wrapper.model


def state(model):
    return (
        {k: v.detach().clone() for k, v in model.state_dict().items()},
        [m.training for m in model.modules()],
        [p.requires_grad for p in model.parameters()],
        next(model.parameters()).device,
    )


@pytest.mark.slow
@pytest.mark.gpu
def test_evaluate_does_not_change_model(cache):
    module = run.as_module(smoke_path()).train()
    for p in module.parameters():
        p.requires_grad_(True)
    sd, modes, grads, dev = state(module)
    ne.evaluate(module, FLIP, ref_model=module, parts=(*ne.DEFAULT_PARTS, "efficiency"), **KW)
    sd2, modes2, grads2, dev2 = state(module)
    assert sd.keys() == sd2.keys() and all(torch.equal(sd[k], sd2[k]) for k in sd)
    assert modes == modes2 and grads == grads2 and dev == dev2
    assert module.training


@pytest.mark.slow
@pytest.mark.gpu
def test_evaluate_repeatable(cache, tmp_path):
    path = smoke_path()
    parts = (*ne.DEFAULT_PARTS, "efficiency")
    a = ne.evaluate(path, FLIP, ref_model=path, parts=parts, out_dir=tmp_path / "a", **KW)
    b = ne.evaluate(path, FLIP, ref_model=path, parts=parts, out_dir=tmp_path / "b", **KW)
    assert not_timing(a).keys() == not_timing(b).keys()
    diff = {k: (a[k], b[k]) for k in not_timing(a) if not same(a[k], b[k])}
    assert diff == {}
    for name in ("test_stats.npz", "boxes.npz"):
        with np.load(tmp_path / "a" / name) as fa, np.load(tmp_path / "b" / name) as fb:
            assert all(
                np.array_equal(fa[k], fb[k], equal_nan=fa[k].dtype.kind == "f") for k in fa.files
            )


@pytest.mark.slow
@pytest.mark.gpu
def test_efficiency_and_latency(cache):
    path = smoke_path()
    m = ne.evaluate(path, None, parts=("efficiency", "latency"), batch=8)
    assert m["params"] > 0 and m["gflops"] > 0 and m["onnx_mb"] > 0
    assert 5 < m["gflops"] < 12  # YOLOv8n with 20 classes: about 8.7
    assert m["lat_gpu_ms"] > 0 and m["lat_cpu_ms"] > 0
    assert m["lat_gpu_iqr_ms"] >= 0 and m["lat_cpu_iqr_ms"] >= 0
    assert "lat_gpu_busy" in m and isinstance(m["lat_gpu_busy"], bool)
    assert 0 <= m["lat_gpu_util_pct"] <= 100
    lat = ne.latency(path, "gpu", runs=20, warmup=5)
    assert lat["lat_gpu_ms"] > 0 and "lat_gpu_busy" in lat
    with pytest.raises(ValueError):
        ne.latency(path, "tpu")


@pytest.mark.slow
@pytest.mark.gpu
def test_ref_cache(cache):
    path = smoke_path()
    ref = run.as_module(path)
    calls = []
    ref.register_forward_hook(lambda *args: calls.append(1))
    a = ne.evaluate(path, None, ref_model=ref, parts=("agreement",), **KW)
    first = len(calls)
    assert first > 0 and a["agree_f1"] == 1.0
    assert len(list(cache.glob("*.npz"))) == 1
    b = ne.evaluate(path, None, ref_model=ref, parts=("agreement",), **KW)
    assert len(calls) == first  # the reference model did not run again
    assert b["agree_f1"] == a["agree_f1"]


@pytest.mark.slow
@pytest.mark.gpu
def test_bootstrap_full_sample(cache, tmp_path):
    path = smoke_path()
    m = ne.evaluate(path, None, parts=("test",), out_dir=tmp_path, **KW)
    stats = tmp_path / "test_stats.npz"
    with np.load(stats) as f:
        n = len(f["image_ids"])
    assert n == KW["limit"]
    full = run.bootstrap_map(stats, image_idx=np.arange(n))
    assert abs(full[0] - m["test_map"]) < 1e-6
    spread = run.bootstrap_map(stats, n=200, seed=0)
    assert spread.shape == (200,) and spread.std() > 0


@pytest.mark.slow
@pytest.mark.gpu
def test_saved_box_files(cache, tmp_path):
    path = smoke_path()
    m = ne.evaluate(path, FLIP, parts=("test", "forget"), out_dir=tmp_path, **KW)
    with np.load(tmp_path / "boxes.npz") as f:
        fs, ft, fb = f["forget_scores"], f["forget_cls_true"], f["forget_cls_bad"]
        ts, tt, tp = f["test_scores"], f["test_cls_true"], f["test_cls_partner"]
        assert len(f["forget_image_id"]) == len(fs) == m["forget_boxes"]
        assert len(f["test_image_id"]) == len(ts) == m["test_boxes"]
    hit = ~np.isnan(fs).any(axis=1)
    assert core.preference_share(fs[hit], fb[hit], ft[hit]) == m["forget_blp"]
    assert float(np.mean(~hit)) == m["forget_missed"]
    hit = ~np.isnan(ts).any(axis=1)
    assert core.preference_share(ts[hit], tp[hit], tt[hit]) == m["test_tcr_pair"]
    assert core.wrong_share(ts[hit], tt[hit]) == m["test_wrong_rate"]


@pytest.mark.slow
@pytest.mark.gpu
def test_script(tmp_path):
    path = smoke_path()
    out = tmp_path / "m.json"
    cmd = [
        sys.executable, str(paths.repo_root() / "scripts" / "evaluate.py"), "--model", str(path),
        "--flip-id", FLIP, "--ref", str(path), "--parts", "test,forget,control,agreement",
        "--out", str(out), "--batch", "8", "--limit", "8",
    ]  # fmt: skip
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=900, check=False)
    assert result.returncode == 0, result.stderr[-2000:]
    metrics = json.loads(out.read_text())
    assert metrics["agree_f1"] == 1.0 and "forget_blp" in metrics
    assert "test_map" in result.stdout and "eval_seconds" in result.stdout
    assert (tmp_path / "test_stats.npz").is_file() and (tmp_path / "boxes.npz").is_file()
