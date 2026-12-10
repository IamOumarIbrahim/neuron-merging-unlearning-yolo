"""M06a Task 2: the merge-plan engine."""

from __future__ import annotations

import tempfile
from copy import deepcopy
from pathlib import Path

import pytest
import torch

from compress_helpers import (
    MODELS,
    coco_model,
    max_diff,
    n_params,
    outputs,
    smoke_model,
)  # fmt: skip
from nmu.compress.convert import to_split_free
from nmu.compress.engine import MergePlan, apply_plan, folded_affine
from nmu.compress.groups import KINDS, build_groups, keep_count

IMGSZ = 320  # test inputs (the channel structure does not depend on the image size)


def _double_model(name: str):
    model = to_split_free(coco_model(name)).double().eval()
    return model, build_groups(model, imgsz=IMGSZ)


def _x(seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(2, 3, IMGSZ, IMGSZ, generator=g, dtype=torch.float64)


@pytest.mark.parametrize("name", MODELS)
def test_identity_plan(name):
    model, groups = _double_model(name)
    x = _x()
    before = outputs(model, x)
    params = n_params(model)
    for g in groups:
        g = g.refresh()
        rows = {}
        for conv_name in g.conv_producers():
            bn = g.bn_of(conv_name)
            w, b = folded_affine(
                model.get_submodule(conv_name), model.get_submodule(bn) if bn else None
            )
            rows[conv_name] = {"weight": w, "bias": b}  # write back the same folded rows
        plan = MergePlan(
            keep=list(range(g.n)), members=[[i] for i in range(g.n)], producer_rows=rows,
            consumer_coef=[[1.0] for _ in range(g.n)],
        )  # fmt: skip
        apply_plan(model, g, plan)
    assert n_params(model) == params
    assert max_diff(before, outputs(model, x)) < 1e-6


def _pick(groups, kind: str):
    """A group of this kind (``plain``: no other kind) with at least 2 channels."""
    for g in groups:
        if g.n < 2:
            continue
        if (kind == "plain" and g.kinds == {"plain"}) or (kind != "plain" and kind in g.kinds):
            return g
    return None


@torch.no_grad()
def _duplicate(model, g, i: int, j: int) -> None:
    """Make channel j an exact copy of channel i in every producer of group g."""
    for name, kind, imap in g.producers:
        m = model.get_submodule(name)
        li, lj = imap[i][0], imap[j][0]
        tensors = [m.weight, m.bias]
        if kind == "bn":
            tensors += [m.running_mean, m.running_var]
        for t in tensors:
            if t is not None:
                t[lj] = t[li]


CASES = [(name, kind) for name in MODELS for kind in KINDS]


@pytest.mark.parametrize(("name", "kind"), CASES)
def test_duplicate_merge_exact(name, kind):
    if kind == "depthwise" and name == "yolov8n":
        pytest.skip("YOLOv8 has no depthwise convolution.")
    model, groups = _double_model(name)
    g = _pick(groups, kind)
    assert g is not None, f"no {kind} group in {name}"
    i, j = 0, g.n - 1
    _duplicate(model, g, i, j)
    x = _x(1)
    before = outputs(model, x)
    params = n_params(model)
    keep = [c for c in range(g.n) if c != j]
    members = [[c, j] if c == i else [c] for c in keep]
    coef = [[1.0, 1.0] if c == i else [1.0] for c in keep]
    apply_plan(model, g, MergePlan(keep, members, None, coef))
    after = outputs(model, x)
    assert n_params(model) < params
    assert [t.shape for t in after] == [t.shape for t in before]
    assert max_diff(before, after) < 1e-4
    # The merge is needed: dropping j without compensation changes the output.
    model2, groups2 = _double_model(name)
    g2 = next(h for h in groups2 if h.root == g.root)
    _duplicate(model2, g2, i, j)
    apply_plan(model2, g2, MergePlan.prune(keep))
    assert max_diff(before, outputs(model2, x)) > 1e-4


def test_duplicate_merge_c2psa_consumer():
    """YOLO11: the SPPF output group, read by the protected C2PSA block."""
    model, groups = _double_model("yolo11n")
    g = [h for h in groups if any(".10.cv1.conv" in c for c, _ in h.consumers)]
    assert len(g) == 1
    g = g[0]
    _duplicate(model, g, 3, 7)
    x = _x(2)
    before = outputs(model, x)
    keep = [c for c in range(g.n) if c != 7]
    members = [[c, 7] if c == 3 else [c] for c in keep]
    apply_plan(model, g, MergePlan(keep, members, None, None))
    assert model.model[10].cv1.conv.in_channels == g.n - 1
    assert max_diff(before, outputs(model, x)) < 1e-4


def _prune_all(model, p: float) -> None:
    for g in build_groups(model):
        g = g.refresh()
        k = keep_count(g.n, p)
        if g.n > 8 and k < g.n:
            apply_plan(model, g, MergePlan.prune(list(range(k))))


@pytest.mark.slow
@pytest.mark.gpu
@pytest.mark.parametrize("name", MODELS)
def test_shapes_kept(name):
    from ultralytics import YOLO

    from nmu.eval import run

    base = to_split_free(smoke_model(name))
    model = deepcopy(base)
    _prune_all(model, 0.3)
    assert n_params(model) < 0.8 * n_params(base)
    x = torch.randn(1, 3, 640, 640)
    a, b = outputs(base, x), outputs(model, x)
    assert [t.shape for t in a] == [t.shape for t in b]
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = Path(tmp) / "pruned.pt"
        torch.save({"model": deepcopy(model).float().eval(), "train_args": {}}, ckpt)
        onnx = YOLO(ckpt).export(format="onnx", opset=17, imgsz=640, dynamic=False,
                                 simplify=False, batch=1, device="cpu", verbose=False)  # fmt: skip
        assert Path(onnx).stat().st_size > 1e6
        import onnxruntime as ort

        sess = ort.InferenceSession(str(onnx), providers=["CPUExecutionProvider"])
        out = sess.run(None, {sess.get_inputs()[0].name: x.numpy()})[0]
        assert out.shape == tuple(a[0].shape)
        assert float(abs(out - b[0].numpy()).max()) < 1e-2
    res = run.ultra_val(model, "smoke32", batch=8)
    assert res["images"] == 32
    assert 0.0 <= res["map"] <= 1.0
