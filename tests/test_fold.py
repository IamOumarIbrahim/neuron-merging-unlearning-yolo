"""M06b Task 1: model folding (``fold``, repairs ``ar``, ``calib``, ``none``)."""

from __future__ import annotations

import itertools
import math
from copy import deepcopy

import numpy as np
import pytest
import torch

from compress_helpers import (
    MODELS,
    coco_model,
    double_model,
    duplicate_channel,
    head_group,
    max_diff,
    n_params,
    outputs,
    smoke_model,
    state_equal,
    x64,
)  # fmt: skip
from nmu.compress import compress, merge_groups
from nmu.compress import fold as fold_mod
from nmu.compress.convert import to_split_free
from nmu.compress.engine import apply_plan
from nmu.compress.groups import build_groups


def _ctx(repair: str = "ar", seed: int = 0, design=None, p: float = 0.3) -> dict:
    return {"method": "fold", "p": p, "seed": seed, "group_design": design, "region": "all",
            "repair": repair, "t": None, "calib_ids": None}  # fmt: skip


# ---------------------------------------------------------------------------
# Exactness
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("repair", ["ar", "none"])
def test_fold_duplicates_exact(repair):
    model, groups = double_model("yolov8n")
    g = head_group(groups, single_producer=True)
    i, j = 2, g.n - 3
    duplicate_channel(model, g, i, j)
    x = x64(1)
    before = outputs(model, x)
    params = n_params(model)
    plan = fold_mod.plan(model, g, g.n - 1, _ctx(repair))
    # Only the two copies are merged; every other channel is a cluster of its own.
    assert [m for m in plan.members if len(m) > 1] == [[i, j]]
    assert len(plan.keep) == g.n - 1
    apply_plan(model, g, plan)
    assert n_params(model) < params
    assert max_diff(before, outputs(model, x)) < 1e-4


@pytest.mark.parametrize("name", MODELS)
def test_fold_p0_identity(name):
    model = coco_model(name)
    net, report = compress(model, "fold", 0.0, "ar")
    assert all(e["skipped"] for e in report["groups"])
    assert state_equal(net, to_split_free(model))
    assert report["params_after"] == report["params_before"]


def test_ar_factor_values():
    rng = np.random.default_rng(0)
    assert fold_mod.ar_factor(rng.normal(size=(1, 27))) == 1.0
    row = rng.normal(size=(1, 27))
    assert fold_mod.ar_factor(np.repeat(row, 3, axis=0)) == pytest.approx(1.0, abs=1e-12)
    # Orthogonal rows: E = 0, factor N / sqrt(N).
    assert fold_mod.ar_factor(np.eye(4)[:, :]) == pytest.approx(2.0, abs=1e-12)
    # Zero rows count as cosine 0 and give no division by zero.
    assert math.isfinite(fold_mod.ar_factor(np.zeros((3, 5))))


@pytest.mark.parametrize("name", MODELS)
def test_ar_singletons_unchanged(name):
    net = to_split_free(coco_model(name))
    ctx = _ctx("ar")
    checked = 0
    for group in build_groups(net):
        g = group.refresh()
        if g.n <= 8:
            continue
        plan = fold_mod.plan(net, g, math.ceil(0.7 * g.n), ctx)
        before = {}
        for conv_name in g.conv_producers():
            bn_name = g.bn_of(conv_name)
            imap = g.producer_map(conv_name)
            local = sorted(imap[q][0] for q in plan.keep)
            mods = [net.get_submodule(conv_name), net.get_submodule(bn_name)]
            for c, mem in enumerate(plan.members):
                if len(mem) == 1:
                    row = imap[mem[0]][0]
                    new = local.index(row)  # position after the other channels are removed
                    before[(conv_name, new)] = [
                        t.detach()[row].clone()
                        for m in mods for t in (m.weight, m.bias, getattr(m, "running_mean", None),
                                                getattr(m, "running_var", None)) if t is not None
                    ]  # fmt: skip
        apply_plan(net, g, plan)
        for (conv_name, new), old in before.items():
            mods = [net.get_submodule(conv_name), net.get_submodule(g.bn_of(conv_name))]
            now = [t.detach()[new] for m in mods
                   for t in (m.weight, m.bias, getattr(m, "running_mean", None),
                             getattr(m, "running_var", None)) if t is not None]  # fmt: skip
            assert all(torch.equal(a, b) for a, b in zip(old, now, strict=True)), conv_name
            checked += 1
    assert checked > 100


def test_ar_is_data_free(monkeypatch):
    import cv2

    from nmu.compress import repair
    from nmu.eval import run

    def boom(*args, **kwargs):
        raise AssertionError("Fold-AR touched data.")

    for mod, attr in [(run, "_batches"), (run, "view_image_ids"), (run, "view_labels"),
                      (run, "load_letterboxed"), (run, "_read_image"), (run, "ultra_val"),
                      (run, "raw_predictions"), (repair, "recalibrate_bn"), (repair, "calib_ids"),
                      (cv2, "imread"), (torch.utils.data.DataLoader, "__iter__")]:  # fmt: skip
        monkeypatch.setattr(mod, attr, boom)
    model = coco_model("yolov8n")
    _, report = compress(model, "fold", 0.3, "ar")
    assert report["params_after"] < report["params_before"]
    with pytest.raises(AssertionError, match="touched data"):
        compress(model, "fold", 0.3, "calib", calib_ids=["x"])


def test_fold_deterministic():
    model = coco_model("yolo11n")
    a, ra = compress(model, "fold", 0.3, "ar", seed=0)
    b, rb = compress(model, "fold", 0.3, "ar", seed=0)
    assert state_equal(a, b)
    assert [e["cluster_sizes"] for e in ra["groups"] if not e["skipped"]] == [
        e["cluster_sizes"] for e in rb["groups"] if not e["skipped"]
    ]


@pytest.mark.parametrize("name", MODELS)
def test_params_fall_with_p(name):
    model = coco_model(name)
    counts = [compress(model, "fold", p, "ar")[1]["params_after"] for p in (0.1, 0.3, 0.5, 0.7)]
    assert all(a > b for a, b in itertools.pairwise(counts)), counts
    assert counts[0] < n_params(model)


@pytest.mark.parametrize("name", MODELS)
def test_clusters_inside_groups(name):
    net = to_split_free(coco_model(name))
    seen = []

    def record(g, plan):
        seen.append((g, plan))

    merge_groups(net, _ctx("ar"), on_plan=record)
    assert len(seen) > 50
    for g, plan in seen:
        # The clusters partition this group's own root channels, kept = lowest index.
        flat = sorted(i for mem in plan.members for i in mem)
        assert flat == list(range(g.n))
        assert all(mem == sorted(mem) and mem[0] == q
                   for q, mem in zip(plan.keep, plan.members, strict=True))  # fmt: skip
        assert set(plan.producer_rows) == set(g.conv_producers())
        # The two halves of a C2f / C3k2 split are never in one group.
        convs = g.conv_producers()
        heads = {c.rsplit(".", 2)[0] for c in convs if c.endswith((".cv0.conv", ".cv1.conv"))}
        for h in heads:
            assert not (f"{h}.cv0.conv" in convs and f"{h}.cv1.conv" in convs), h


# ---------------------------------------------------------------------------
# Variance repair on images
# ---------------------------------------------------------------------------


def _bn_variances(model, bn_names, ids, dev) -> dict[str, torch.Tensor]:
    """Per-channel variance of every listed BatchNorm's output over the images."""
    from nmu.eval import run

    acc = {name: [0.0, 0.0, 0] for name in bn_names}
    hooks = []
    for name in bn_names:
        def hook(_m, _i, out, name=name):
            o = out.detach().double().transpose(0, 1).flatten(1)
            a = acc[name]
            a[0] = a[0] + o.sum(1)
            a[1] = a[1] + (o * o).sum(1)
            a[2] += o.shape[1]
        hooks.append(model.get_submodule(name).register_forward_hook(hook))
    model.to(dev).eval()
    try:
        with torch.no_grad():
            for _, x, _ in run._batches(ids, 8):
                model(x.to(dev).float() / 255.0)
    finally:
        for h in hooks:
            h.remove()
        model.cpu()
    return {k: (s2 / n - (s1 / n) ** 2).cpu() for k, (s1, s2, n) in acc.items()}


@pytest.mark.gpu
def test_ar_fixes_variance():
    from nmu.eval import run

    base = to_split_free(smoke_model("yolov8n"))
    ids = run.view_image_ids("val")[:64]
    dev = run.device()
    plans = {}
    nets = {}
    for repair in ("ar", "none"):
        net = deepcopy(base)
        rec = []
        merge_groups(net, _ctx(repair, p=0.5), on_plan=lambda g, plan, rec=rec: rec.append((g, plan)))
        plans[repair], nets[repair] = rec, net
    # The clusters of the first group are the same for both repairs (the factor
    # comes after clustering). Later groups can differ: a convolution merged with the
    # AR factor can be a consumer of a later group, whose features then change.
    assert plans["ar"][0][1].members == plans["none"][0][1].members
    bn_names = sorted({g.bn_of(c) for g, _ in plans["ar"] for c in g.conv_producers()})
    var0 = _bn_variances(base, bn_names, ids, dev)
    score = {}
    for repair in ("ar", "none"):
        var = _bn_variances(nets[repair], bn_names, ids, dev)
        logs = []
        for g, plan in plans[repair]:
            for conv_name in g.conv_producers():
                bn = g.bn_of(conv_name)
                imap = g.producer_map(conv_name)
                local = sorted(imap[q][0] for q in plan.keep)
                ratios = []
                for mem in plan.members:
                    new = local.index(imap[mem[0]][0])
                    orig = var0[bn][[imap[i][0] for i in mem]].mean()
                    ratios.append(float(var[bn][new] / orig))
                logs.append(abs(math.log(float(np.mean(ratios)))))
        score[repair] = float(np.mean(logs))
    assert score["ar"] < score["none"], score
