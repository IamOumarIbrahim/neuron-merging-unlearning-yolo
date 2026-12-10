"""M06b Task 2 and fix 1: Neuron Merging adapted to SiLU (``nm_silu`` with an intercept,
``nm_silu_noshift`` without) and the ReLU rule (``nm_vanilla``)."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

import nmu.compress as nc
from compress_helpers import (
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
from nmu.compress import compress, merge_groups, nm
from nmu.compress.convert import to_split_free
from nmu.compress.engine import MergePlan, apply_plan, consumer_bn, folded_affine
from nmu.compress.groups import build_groups

NM_METHODS = ["nm_silu", "nm_silu_noshift", "nm_vanilla"]


def _ctx(method: str, t=None) -> dict:
    return {"method": method, "p": 0.3, "seed": 0, "group_design": None, "region": "all",
            "repair": "none", "t": t, "calib_ids": None}  # fmt: skip


def _silu(z):
    return z / (1.0 + np.exp(-z))


# ---------------------------------------------------------------------------
# The SiLU coefficient
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("mu", "sigma"), [(0.0, 1.0), (-2.0, 0.5), (1.5, 3.0), (0.3, 0.01),
                                           (-0.7, 8.0)])  # fmt: skip
def test_alpha_identity(mu, sigma):
    assert abs(nm.silu_alpha(1.0, 0.0, mu, sigma) - 1.0) < 1e-9


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_alpha_monte_carlo(seed):
    rng = np.random.default_rng(seed)
    S, B, mu, sigma = rng.uniform(0.3, 2.0), rng.uniform(-1.0, 1.0), rng.uniform(-1.5, 1.5), \
        rng.uniform(0.3, 2.0)  # fmt: skip
    z = rng.normal(mu, sigma, size=1_000_000)
    base = _silu(z)
    mc = float(np.mean(_silu(S * z + B) * base) / np.mean(base * base))
    assert abs(nm.silu_alpha(S, B, mu, sigma) - mc) < 1e-3, (S, B, mu, sigma)


def test_alpha_negative_gamma():
    for S, B, mu, g in [(0.8, 0.2, 0.5, 1.3), (1.7, -0.4, -1.0, 0.4)]:
        assert nm.silu_alpha(S, B, mu, -g) == nm.silu_alpha(S, B, mu, g)
    # A tiny or zero scale stays finite: z is then (almost) the constant mu.
    assert np.isfinite(nm.silu_alpha(1.3, 0.1, 0.5, 1e-12))
    assert nm.silu_alpha(1.3, 0.1, 0.0, 0.0) == 1.3  # SiLU(z) = 0: the ReLU rule


def test_alpha_relu_limit():
    # For large positive z SiLU is the identity on the bulk: alpha -> S when B = 0.
    assert nm.silu_alpha(1.7, 0.0, 50.0, 1.0) == pytest.approx(1.7, rel=1e-9)


# ---------------------------------------------------------------------------
# The SiLU fit with an intercept (fix 1)
# ---------------------------------------------------------------------------


def _mc_case(seed: int):
    """A seeded random case and 10^6 Monte Carlo samples of ``f`` and ``g``.

    Stratified sampling (one uniform draw in each of 10^6 equal strata, mapped through
    the normal quantile): plain sampling leaves a standard error of about 1e-3 on the
    fitted slope when ``mu`` sits near the SiLU minimum (seed 0), too close to the
    1e-3 tolerance.
    """
    from scipy.special import ndtri

    rng = np.random.default_rng(seed)
    S, B, mu, sigma = rng.uniform(0.3, 2.0), rng.uniform(-1.0, 1.0), rng.uniform(-1.5, 1.5), \
        rng.uniform(0.3, 2.0)  # fmt: skip
    n = 1_000_000
    z = mu + sigma * ndtri((np.arange(n) + rng.uniform(size=n)) / n)
    return (S, B, mu, sigma), _silu(S * z + B), _silu(z)


@pytest.mark.parametrize(("mu", "sigma"), [(0.0, 1.0), (-2.0, 0.5), (1.5, 3.0), (0.3, 0.01),
                                           (-0.7, 8.0)])  # fmt: skip
def test_affine_identity(mu, sigma):
    alpha, delta = nm.silu_affine(1.0, 0.0, mu, sigma)
    assert abs(alpha - 1.0) < 1e-9
    assert abs(delta) < 1e-9


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_affine_monte_carlo(seed):
    case, f, g = _mc_case(seed)
    cov = np.cov(f, g, bias=True)
    alpha_mc = float(cov[0, 1] / cov[1, 1])
    delta_mc = float(f.mean() - alpha_mc * g.mean())
    alpha, delta = nm.silu_affine(*case)
    assert abs(alpha - alpha_mc) < 1e-3, case
    assert abs(delta - delta_mc) < 1e-3, case


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_affine_beats_noshift(seed):
    case, f, g = _mc_case(seed)
    alpha, delta = nm.silu_affine(*case)
    alpha0 = nm.silu_alpha(*case)
    mse = float(np.mean((f - alpha * g - delta) ** 2))
    mse0 = float(np.mean((f - alpha0 * g) ** 2))
    assert mse <= mse0, (case, mse, mse0)


def test_affine_degenerate():
    # SiLU(z) is constant: Var(g) = 0, so the ReLU rule (S, 0).
    assert nm.silu_affine(1.3, 0.1, 0.0, 0.0) == (1.3, 0.0)
    assert nm.silu_affine(0.8, 0.2, 0.5, -1.3) == nm.silu_affine(0.8, 0.2, 0.5, 1.3)


# ---------------------------------------------------------------------------
# Plans
# ---------------------------------------------------------------------------


def _lowest_norm(model, g) -> int:
    conv = g.conv_producers()[0]
    bn = g.bn_of(conv)
    a, _ = folded_affine(model.get_submodule(conv), model.get_submodule(bn))
    rows = [r[0] for r in g.producer_map(conv)]
    return int(a[rows].flatten(1).norm(dim=1).argmin())


@pytest.mark.parametrize("method", NM_METHODS)
def test_nm_duplicates_exact(method):
    model, groups = double_model("yolov8n")
    g = head_group(groups, single_producer=True)
    i = _lowest_norm(model, g)
    j = (i + 5) % g.n
    duplicate_channel(model, g, i, j, consumers=False)
    x = x64(1)
    before = outputs(model, x)
    params = n_params(model)
    plan = nm.plan(model, g, g.n - 1, _ctx(method))
    q, r = min(i, j), max(i, j)  # equal norms: the lower index is kept
    assert plan.removed(g.n) == [r]
    cluster = next(m for m in plan.members if len(m) > 1)
    coef = next(c for m, c in zip(plan.members, plan.consumer_coef, strict=True) if len(m) > 1)
    assert cluster == [q, r]
    assert coef[1] == pytest.approx(1.0, abs=1e-12)  # S = 1, B = 0, so alpha = 1
    if method == "nm_silu":
        shift = next(c for m, c in zip(plan.members, plan.consumer_shift, strict=True)
                     if len(m) > 1)  # fmt: skip
        assert abs(shift[1]) < 1e-12  # delta = 0
    else:
        assert plan.consumer_shift is None
    apply_plan(model, g, plan)
    assert n_params(model) < params
    assert max_diff(before, outputs(model, x)) < 1e-4


def test_nm_threshold(monkeypatch):
    model = coco_model("yolo11n")
    # Nothing is compensated with t above every cosine similarity.
    seen = []
    merge_groups(to_split_free(model), _ctx("nm_silu", t=1.01), on_plan=lambda g, p: seen.append(p))
    assert seen and all(len(m) == 1 for p in seen for m in p.members)
    # The result equals plain pruning of the same kept channels.
    monkeypatch.setitem(
        nc._PLANS, "l2_prune", lambda model, g, k, ctx: MergePlan.prune(nm.keep_by_norm(model, g, k))
    )
    a, _ = compress(model, "nm_silu", 0.3, "none", t=1.01)
    b, _ = compress(model, "l2_prune", 0.3, "none")
    assert state_equal(a, b)
    # With the default t, some channels are compensated and the model differs.
    c, report = compress(model, "nm_silu", 0.3, "none")
    assert sum(e.get("merged", 0) for e in report["groups"]) > 0
    assert not state_equal(a, c)


@pytest.mark.parametrize("method", NM_METHODS)
def test_nm_deterministic(method):
    model = coco_model("yolov8n")
    a, ra = compress(model, method, 0.3, "none")
    b, rb = compress(model, method, 0.3, "none")
    assert state_equal(a, b)
    assert ra["groups"] == rb["groups"]


def test_nm_silu_differs_from_vanilla():
    model = coco_model("yolov8n")
    a, _ = compress(model, "nm_silu", 0.3, "none")
    b, _ = compress(model, "nm_vanilla", 0.3, "none")
    assert not state_equal(a, b)
    # Producers do not change: every BatchNorm row of the result is an original row.
    ref = to_split_free(model)
    for name in ("model.22.cv2.0.0.bn", "model.15.cv2.bn"):
        orig = {float(v) for v in ref.get_submodule(name).weight.detach()}
        assert {float(v) for v in a.get_submodule(name).weight.detach()} <= orig


def test_ar_only_for_fold():
    model = coco_model("yolov8n")
    with pytest.raises(ValueError, match="only with fold"):
        compress(model, "nm_silu", 0.3, "ar")
    with pytest.raises(ValueError, match="group_design"):
        compress(model, "nm_silu", 0.3, "none", group_design={"type": "G1", "g": 2})


# ---------------------------------------------------------------------------
# The shift in the consumers (fix 1)
# ---------------------------------------------------------------------------


def _consumer_out(model, name: str, x: torch.Tensor) -> torch.Tensor:
    """The pre-activation output of consumer ``name``: after its BatchNorm, if any."""
    bn = consumer_bn(model, name)
    layer = bn if bn is not None else model.get_submodule(name)
    seen = []
    handle = layer.register_forward_hook(lambda m, i, o: seen.append(o.detach().clone()))
    try:
        outputs(model, x)
    finally:
        handle.remove()
    return seen[0]


@pytest.mark.parametrize("producer", ["model.22.cv2.0.0.conv", "model.22.cv2.0.1.conv"])
def test_shift_interior_exact(producer):
    # cv2.0.0 feeds a 3x3 consumer with BatchNorm, cv2.0.1 a 1x1 head conv with a bias.
    x = x64(2)
    delta = 0.37
    results = []
    for shift in (0.0, delta):
        model, groups = double_model("yolov8n")
        g = next(g for g in groups if g.conv_producers() == [producer])
        ((cname, imap),) = g.consumers
        conv = model.get_submodule(cname)
        r = 3
        cols = imap[r]
        w_r = conv.weight.detach()[:, cols].sum(dim=(1, 2, 3)).clone()
        bn = consumer_bn(model, cname)
        scale = (bn.weight / torch.sqrt(bn.running_var + bn.eps)).detach().clone() \
            if bn is not None else torch.ones_like(w_r)  # fmt: skip
        keep = [i for i in range(g.n) if i != r]
        members = [[q] for q in keep]
        members[0] = [keep[0], r]
        plan = MergePlan(keep=keep, members=members,
                         consumer_coef=[[1.0] * len(m) if len(m) == 1 else [1.0, 0.0] for m in members],
                         consumer_shift=[[0.0] * len(m) if len(m) == 1 else [0.0, shift]
                                         for m in members])  # fmt: skip
        apply_plan(model, g, plan)
        results.append(_consumer_out(model, cname, x))
    assert (bn is not None) == producer.endswith("0.0.conv")
    pad = conv.padding[0]
    inner = (slice(None), slice(None), slice(pad, -pad or None), slice(pad, -pad or None))
    diff = (results[1] - results[0])[inner]
    want = (scale * delta * w_r).view(1, -1, 1, 1).expand_as(diff)
    assert float((diff - want).abs().max()) < 1e-10
    assert float(want.abs().max()) > 1e-3  # the shift is not trivially zero


def test_shift_checks():
    with pytest.raises(ValueError, match="one value per cluster member"):
        MergePlan(keep=[0], members=[[0, 1]], consumer_shift=[[0.0]]).check(2)
    with pytest.raises(ValueError, match="cannot carry a shift"):
        MergePlan(keep=[0], members=[[0, 1]], consumer_shift=[[0.5, 0.0]]).check(2)


def test_nm_silu_sppf_negative_alpha_dropped(monkeypatch):
    model = to_split_free(coco_model("yolov8n"))
    g = next(g for g in build_groups(model) if "sppf" in g.kinds)
    k = g.n - 10
    for sign in (1.0, -1.0):
        monkeypatch.setattr(nm, "silu_affine", lambda S, B, mu, sigma, s=sign: (s * 0.5, 0.1))
        plan = nm.plan(model, g, k, _ctx("nm_silu", t=-1.0))
        merged = sum(len(m) - 1 for m in plan.members)
        assert merged == (10 if sign > 0 else 0)
    # nm_silu_noshift does not drop: it keeps the M06b behaviour.
    plan = nm.plan(model, g, k, _ctx("nm_silu_noshift", t=-1.0))
    assert sum(len(m) - 1 for m in plan.members) == 10


def _m06b_plan(model, group, k, ctx):
    """The M06b ``nm_silu`` plan, written out again: ``silu_alpha``, no shift."""
    t = nm.T_DEFAULT if ctx.get("t") is None else float(ctx["t"])
    data = nm._producer_data(model, group)
    keep = nm.keep_by_norm(model, group, k)
    removed = [i for i in range(group.n) if i not in set(keep)]
    extra = {q: [] for q in keep}
    for r, q, cos, S, Bs in nm.partners(data, keep, removed):
        if cos >= t:
            alphas = [nm.silu_alpha(S, B, d["beta"][q], d["gamma"][q])
                      for d, B in zip(data, Bs, strict=True)]  # fmt: skip
            extra[q].append((r, float(np.mean(alphas))))
    members = [[q, *(r for r, _ in sorted(extra[q]))] for q in keep]
    coefs = [[1.0, *(a for _, a in sorted(extra[q]))] for q in keep]
    return MergePlan(keep=keep, members=members, consumer_coef=coefs,
                     consumer_shift=[[0.0] * len(m) for m in members])  # fmt: skip


@pytest.mark.parametrize("name", ["yolov8n", "yolo11n"])
def test_noshift_unchanged(name, monkeypatch):
    monkeypatch.setitem(nc._PLANS, "m06b_nm_silu", _m06b_plan)
    model = coco_model(name)
    a, ra = compress(model, "nm_silu_noshift", 0.3, "none")
    b, rb = compress(model, "m06b_nm_silu", 0.3, "none")
    assert state_equal(a, b)
    assert [e.get("merged") for e in ra["groups"]] == [e.get("merged") for e in rb["groups"]]
    c, _ = compress(model, "nm_silu", 0.3, "none")
    assert not state_equal(a, c)


# ---------------------------------------------------------------------------
# Informational: mAP of the smoke models (no threshold, numbers for the report)
# ---------------------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.gpu
@pytest.mark.parametrize("name", ["yolov8n", "yolo11n"])
def test_smoke_map_nm(name):
    from nmu import paths
    from nmu.eval import run

    if not (paths.views_dir() / "smoke32.yaml").is_file():
        pytest.skip("View smoke32 missing: pixi run python scripts/train.py --smoke")
    model = smoke_model(name)
    base = run.ultra_val(model, "smoke32", batch=8)["map"]
    print(f"\n{name} original: test_map {base:.4f}")
    for region in ("head", "all"):
        for method in NM_METHODS:
            net, report = compress(model, method, 0.3, "none", region=region)
            m = run.ultra_val(net, "smoke32", batch=8)["map"]
            assert math.isfinite(m)
            merged = sum(e.get("merged", 0) for e in report["groups"])
            print(f"{name} region {region} {method}: test_map {m:.4f} (merged {merged})")
