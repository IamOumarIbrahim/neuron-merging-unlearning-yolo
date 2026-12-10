"""M06b Task 2: Neuron Merging adapted to SiLU (``nm_silu``) and the ReLU rule (``nm_vanilla``)."""

from __future__ import annotations

import numpy as np
import pytest

import nmu.compress as nc
from compress_helpers import (
    coco_model,
    double_model,
    duplicate_channel,
    head_group,
    max_diff,
    n_params,
    outputs,
    state_equal,
    x64,
)  # fmt: skip
from nmu.compress import compress, merge_groups, nm
from nmu.compress.convert import to_split_free
from nmu.compress.engine import MergePlan, apply_plan, folded_affine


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
# Plans
# ---------------------------------------------------------------------------


def _lowest_norm(model, g) -> int:
    conv = g.conv_producers()[0]
    bn = g.bn_of(conv)
    a, _ = folded_affine(model.get_submodule(conv), model.get_submodule(bn))
    rows = [r[0] for r in g.producer_map(conv)]
    return int(a[rows].flatten(1).norm(dim=1).argmin())


@pytest.mark.parametrize("method", ["nm_silu", "nm_vanilla"])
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


@pytest.mark.parametrize("method", ["nm_silu", "nm_vanilla"])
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
