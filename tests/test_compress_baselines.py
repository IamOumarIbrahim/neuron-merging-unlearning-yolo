"""M06a Task 3: BN-scale pruning, quantization, repair, save and load, recovery."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import pytest
import torch

from compress_helpers import MODELS, coco_model, n_params, smoke_model, smoke_path
from nmu import paths
from nmu.compress import compress, load_model, save_model
from nmu.compress.baselines import bn_prune_plan, bn_scores
from nmu.compress.convert import to_split_free
from nmu.compress.groups import build_groups, region_bounds
from nmu.compress.io import load_report


def _entry(report: dict, root: str) -> dict:
    return next(e for e in report["groups"] if e["root"] == root)


def _need_views(*views: str) -> None:
    for v in views:
        if not (paths.views_dir() / f"{v}.yaml").is_file():
            pytest.skip(f"View {v} missing: pixi run python scripts/train.py --smoke")


# ---------------------------------------------------------------------------
# BN-scale pruning
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", MODELS)
def test_bn_prune_lowest_gamma(name):
    model = coco_model(name)
    ref = to_split_free(model)
    groups = build_groups(ref)
    # A residual group: several BatchNorms add up to the score.
    g = next(g for g in groups if "residual" in g.kinds and g.n > 8)
    score = bn_scores(ref, g)
    k = max(8, (7 * g.n + 9) // 10)  # ceil(0.7 n) in integer arithmetic
    want_removed = sorted(sorted(range(g.n), key=lambda i: (float(score[i]), -i))[: g.n - k])
    plan = bn_prune_plan(ref, g, k, {})
    assert plan.removed(g.n) == want_removed
    assert len(plan.keep) == k
    # Through the dispatcher: the BatchNorms keep exactly the other channels.
    net, report = compress(model, "bn_prune", 0.3, "none")
    e = _entry(report, g.root)
    assert e["n"] == g.n and e["k"] == k and not e["skipped"]
    kept = [i for i in range(g.n) if i not in want_removed]
    for pname, kind, imap in g.producers:
        if kind == "bn":
            before = ref.get_submodule(pname).weight.detach()[[imap[i][0] for i in kept]]
            assert torch.equal(net.get_submodule(pname).weight.detach(), before)
    assert report["params_after"] < report["params_before"]
    assert report["params_after"] == n_params(net)
    for key in ("method", "p", "repair", "region", "params_before", "params_after", "wall_s"):
        assert key in report


@pytest.mark.parametrize("name", MODELS)
def test_width_floor(name):
    net, report = compress(coco_model(name), "bn_prune", 0.98, "none")
    assert report["groups"]
    small = [e for e in report["groups"] if e["n"] <= 8]
    for e in report["groups"]:
        if e["n"] <= 8:
            assert e["skipped"] and e["reason"] == "n<=8"
            assert e["k"] == e["n"]
        else:
            assert not e["skipped"]
            assert e["k"] == max(8, math.ceil(0.02 * e["n"])) == 8
            assert net.get_submodule(e["root"]).out_channels == 8
    if name == "yolo11n":
        assert small, "YOLO11n has a group of 8 channels"
    x = torch.randn(1, 3, 320, 320)
    with torch.no_grad():
        y, _ = net(x)
    assert y.shape[1] == 4 + net.model[-1].nc


@pytest.mark.parametrize("name", MODELS)
def test_region_only_head(name):
    model = coco_model(name)
    net, report = compress(model, "bn_prune", 0.3, "none", region="head")
    _, head = region_bounds(model)
    before, after = model.state_dict(), net.state_dict()
    for key, value in before.items():
        layer = int(key.split(".")[1])
        if layer >= head:
            continue
        prefix = f"model.{layer}.cv1."
        if key.startswith(prefix) and f"model.{layer}.cv0.conv.weight" in after:
            # A C2f/C3k2 first convolution, split in two halves by the conversion.
            half0 = after[key.replace(prefix, f"model.{layer}.cv0.", 1)]
            half1 = after[key]
            if value.ndim == 0:
                assert torch.equal(half0, value) and torch.equal(half1, value), key
            else:
                assert torch.equal(torch.cat([half0, half1]), value), key
        else:
            assert torch.equal(after[key], value), key
    done = [e for e in report["groups"] if not e["skipped"]]
    assert done and all(e["region"] == "head" for e in done)
    assert all(e["reason"] == "region" for e in report["groups"] if e["region"] != "head")
    assert report["params_after"] < report["params_before"]


# ---------------------------------------------------------------------------
# Quantization
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize(("method", "top"), [("int8", 255), ("int4", 15)])
def test_quant_levels(name, method, top):
    from ultralytics.nn.modules.block import DFL

    model = coco_model(name)
    net, report = compress(model, method, 0.0, "none")
    assert not any(isinstance(m, torch.nn.BatchNorm2d) for m in net.modules())  # fused first
    dfl = next(m for m in net.modules() if isinstance(m, DFL)).conv
    assert torch.equal(dfl.weight, torch.arange(16, dtype=torch.float32).view(1, 16, 1, 1))
    count = 0
    for m in net.modules():
        if isinstance(m, torch.nn.Conv2d) and m is not dfl:
            w = m.weight.detach().reshape(m.weight.shape[0], -1)
            assert w.dtype == torch.float32
            for row in w:
                assert torch.unique(row).numel() <= top
            count += 1
    assert count == report["quantized_convs"] > 50
    assert report["params_after"] <= report["params_before"]
    with pytest.raises(ValueError):
        compress(model, method, 0.0, "calib", calib_ids=["x"])


# ---------------------------------------------------------------------------
# Repair, save and load, recovery (GPU)
# ---------------------------------------------------------------------------


@pytest.mark.gpu
def test_calib_changes_bn():
    from nmu.eval import run

    _need_views("smoke64")
    model = smoke_model("yolo11n")
    ids = sorted(run.view_image_ids("smoke64"))[:16]
    plain, _ = compress(model, "bn_prune", 0.3, "none")
    calib, report = compress(model, "bn_prune", 0.3, "calib", calib_ids=ids, calib_batch=8)
    assert report["repair"] == "calib"
    pa, pb = dict(plain.named_parameters()), dict(calib.named_parameters())
    assert pa.keys() == pb.keys()
    for key, value in pa.items():
        assert torch.equal(value, pb[key]), key
    bns = [(a, b) for a, b in zip(plain.modules(), calib.modules(), strict=True)
           if isinstance(a, torch.nn.BatchNorm2d)]  # fmt: skip
    changed = sum(not torch.allclose(a.running_mean, b.running_mean) for a, b in bns)
    assert changed > 0.9 * len(bns)
    assert all(b.momentum == a.momentum for a, b in bns)
    assert not calib.training


@pytest.mark.gpu
def test_save_load_roundtrip(tmp_path):
    from ultralytics import YOLO

    from nmu.eval import run

    _need_views("smoke32")
    # Head only: BN-scale pruning of the whole smoke model gives mAP 0 (no recovery),
    # which would make the comparison below trivial.
    net, report = compress(smoke_model("yolo11n"), "bn_prune", 0.3, "none", region="head")
    path = tmp_path / "pruned.pt"
    save_model(net, path, report)
    assert not path.with_name(path.name + ".tmp").exists()
    loaded = YOLO(path)
    assert n_params(loaded.model) == n_params(net) == report["params_after"]
    assert n_params(load_model(path)) == n_params(net)
    assert load_report(path)["params_after"] == report["params_after"]
    map_mem = run.ultra_val(net, "smoke32", batch=8)["map"]
    map_file = run.ultra_val(loaded, "smoke32", batch=8)["map"]
    assert abs(map_mem - map_file) < 1e-6
    assert map_mem > 0.0


@pytest.mark.slow
@pytest.mark.gpu
def test_recover_keeps_widths():
    from nmu.compress.recover import recover
    from nmu.train import remove_run

    _need_views("smoke64", "smoke32")
    net, report = compress(smoke_model("yolo11n"), "bn_prune", 0.3, "none")
    run_id = "smoke-m06a-recover"
    remove_run("smoke", run_id)
    try:
        out = recover(net, "smoke64", run_id, seed=0, epochs=1, batch=8, workers=2)
    finally:
        remove_run("smoke", run_id)
    assert n_params(out) == n_params(net) == report["params_after"]
    assert all(p.dtype == torch.float32 for p in out.parameters())
    assert [m.weight.shape for m in out.modules() if isinstance(m, torch.nn.Conv2d)] == [
        m.weight.shape for m in net.modules() if isinstance(m, torch.nn.Conv2d)
    ]


# ---------------------------------------------------------------------------
# Script
# ---------------------------------------------------------------------------


def _script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "compress.py"
    spec = importlib.util.spec_from_file_location("compress_script", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_script_default_calib_view():
    mod = _script()
    assert mod.default_calib_view(Path("/x/T-yolov8n-confusion_r10_s3-e100/last.pt")) == (
        "retain_r10_s3"
    )
    assert mod.default_calib_view(Path("/x/A-yolo11n-uniform_r05_s0-ft/model.pt")) == (
        "retain_r05_s0"
    )
    assert mod.default_calib_view(Path("/r/smoke/smoke-yolo11n/weights/last.pt")) == "smoke64"
    assert mod.default_calib_view(Path("/x/other.pt")) is None


def test_script_int8(tmp_path):
    out = tmp_path / "q.pt"
    src = smoke_path("yolov8n")
    code = _script().main(
        ["--model", str(src), "--method", "int8", "--p", "0", "--repair", "none", "--out", str(out)]
    )
    assert code == 0
    report = json.loads(out.with_name("q.pt.json").read_text())
    assert report["method"] == "int8" and report["quantized_convs"] > 50
    assert load_report(out)["method"] == "int8"
