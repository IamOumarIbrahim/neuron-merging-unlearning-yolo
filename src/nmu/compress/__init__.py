"""Compression: split-free conversion, coupled channel groups, the merge-plan engine,
BN-scale pruning, weight quantization, BatchNorm repair, save and load.

``compress`` is the one entry point. Plan-based methods (``bn_prune`` here, ``fold``,
``nm_silu``, ``nm_silu_noshift`` and ``nm_vanilla`` from M06b) are registered with ``register(name,
plan_fn)``. A plan function is called once per group that is compressed::

    plan_fn(model, group, k, ctx) -> MergePlan

``model`` is the split-free working copy (already changed by the groups before),
``group`` a fresh ``ChannelGroup`` snapshot, ``k`` the number of channels to keep
(width floor applied, or set by a group-size design) and ``ctx`` a dict with
``method``, ``p``, ``seed``, ``group_design``, ``region``, ``repair``, ``t`` and
``calib_ids``. Returning ``None`` leaves the group unchanged (it is reported as
skipped with the reason ``"plan"``).

Repairs: ``none``, ``calib`` (BatchNorm recalibration on images) and ``ar`` (Fold-AR:
the factor is applied inside the ``fold`` plan, so its own step does nothing; it is
allowed only with ``fold``).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from copy import deepcopy

from torch import nn

from nmu.compress import designs, fold, nm
from nmu.compress.baselines import LEVELS, bn_prune_plan, quantize
from nmu.compress.convert import to_split_free
from nmu.compress.engine import MergePlan, apply_plan
from nmu.compress.groups import ChannelGroup, build_groups, keep_count
from nmu.compress.io import load_model, save_model
from nmu.compress.repair import recalibrate_bn

__all__ = [
    "REGIONS",
    "ChannelGroup",
    "MergePlan",
    "apply_plan",
    "build_groups",
    "compress",
    "keep_count",
    "load_model",
    "methods",
    "register",
    "register_repair",
    "save_model",
    "to_split_free",
]  # fmt: skip

REGIONS = ("all", "backbone", "neck", "head")
MIN_GROUP = 8  # groups with n <= 8 are skipped (spec width floor)

PlanFn = Callable[[nn.Module, ChannelGroup, int, dict], MergePlan | None]
RepairFn = Callable[[nn.Module, dict], None]

_PLANS: dict[str, PlanFn] = {}
_REPAIRS: dict[str, RepairFn] = {}


def register(name: str, plan_fn: PlanFn) -> None:
    """Register a plan-based compression method under ``name``."""
    if name in LEVELS:
        raise ValueError(f"{name} is a quantization method.")
    _PLANS[name] = plan_fn


def register_repair(name: str, repair_fn: RepairFn) -> None:
    """Register a repair variant: ``repair_fn(model, ctx)`` changes ``model`` in place."""
    _REPAIRS[name] = repair_fn


def methods() -> list[str]:
    return sorted([*_PLANS, *LEVELS])


def _repair_none(model: nn.Module, ctx: dict) -> None:
    return None


def _repair_calib(model: nn.Module, ctx: dict) -> None:
    from nmu.eval import run

    ids = ctx.get("calib_ids")
    if not ids:
        raise ValueError('repair="calib" needs calib_ids (512 retain image IDs).')
    model.to(run.device())
    try:
        recalibrate_bn(model, list(ids), batch=ctx.get("calib_batch", 32))
    finally:
        model.cpu()


register("bn_prune", bn_prune_plan)
register("fold", fold.plan)
register("nm_silu", nm.plan)
register("nm_silu_noshift", nm.plan)
register("nm_vanilla", nm.plan)
register_repair("none", _repair_none)
register_repair("calib", _repair_calib)
register_repair("ar", _repair_none)  # Fold-AR: applied inside the fold plan

ONLY_FOR = {"ar": ("fold",)}  # repairs limited to some methods
DESIGN_METHODS = ("fold",)  # methods that accept a group_design


def _n_params(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def _keep(g: ChannelGroup, ctx: dict) -> tuple[int, str | None]:
    """``(k, reason)`` of one group: ``reason`` is set when the group is skipped."""
    region = ctx["region"]
    if region != "all" and g.region != region:
        return g.n, "region"
    if g.n <= MIN_GROUP:
        return g.n, f"n<={MIN_GROUP}"
    if ctx.get("group_design") is not None:
        return designs.keep_for(ctx["group_design"], g.n, ctx["p"])
    k = keep_count(g.n, ctx["p"])
    return (g.n, "k>=n") if k >= g.n else (k, None)


def merge_groups(
    net: nn.Module,
    ctx: dict,
    on_plan: Callable[[ChannelGroup, MergePlan], None] | None = None,
) -> list[dict]:
    """Run the plan method ``ctx["method"]`` on every group of the split-free ``net``.

    Groups are handled in order, each on the model the groups before changed.
    ``on_plan(group, plan)`` (optional) sees every applied plan before it is applied.
    Returns one report entry per group.
    """
    plan_fn = _PLANS[ctx["method"]]
    entries = []
    for group in build_groups(net):
        g = group.refresh()
        entry = {"gid": g.gid, "root": g.root, "region": g.region, "n": g.n, "k": g.n,
                 "skipped": True, "reason": None}  # fmt: skip
        k, reason = _keep(g, ctx)
        plan = None if reason else plan_fn(net, g, k, ctx)
        if reason:
            entry["reason"] = reason
        elif plan is None:
            entry["reason"] = "plan"
        else:
            if on_plan is not None:
                on_plan(g, plan)
            apply_plan(net, g, plan)
            sizes: dict[str, int] = {}
            for mem in plan.members:
                sizes[str(len(mem))] = sizes.get(str(len(mem)), 0) + 1
            kept = len(plan.keep)
            entry.update(k=kept, skipped=False, removed_share=(g.n - kept) / g.n,
                         cluster_sizes=dict(sorted(sizes.items(), key=lambda kv: int(kv[0]))),
                         merged=sum(len(m) - 1 for m in plan.members))  # fmt: skip
        entries.append(entry)
    return entries


def compress(
    model,
    method: str,
    p: float,
    repair: str,
    calib_ids: list[str] | None = None,
    region: str = "all",
    group_design: dict | None = None,
    seed: int = 0,
    calib_batch: int = 32,
    t: float | None = None,
) -> tuple[nn.Module, dict]:
    """Compress a copy of ``model``. Returns the FP32 eval-mode model (CPU) and a report.

    ``model`` is a module, a ``YOLO`` object or a ``.pt`` path; it is not changed.
    Plan methods remove channels in every unprotected group of ``region`` with one
    ratio ``p``: a group keeps ``k = max(8, ceil((1 - p) n))`` channels and a group
    with ``n <= 8`` is skipped. Quantization methods (``int8``, ``int4``) ignore ``p``
    and ``region`` and allow only ``repair="none"``. ``group_design`` (``fold`` only,
    see ``nmu.compress.designs``) sets ``k`` per group instead of ``p``. ``t`` is the
    cosine threshold of the NM methods (default 0.1).
    """
    from nmu.eval import run

    t0 = time.perf_counter()
    if region not in REGIONS:
        raise ValueError(f"region must be one of {REGIONS}, got {region}.")
    if repair not in _REPAIRS:
        raise ValueError(f"Unknown repair {repair}, expected one of {sorted(_REPAIRS)}.")
    if not 0.0 <= p < 1.0:
        raise ValueError(f"p must be in [0, 1), got {p}.")
    if repair in ONLY_FOR and method not in ONLY_FOR[repair]:
        raise ValueError(f'repair="{repair}" works only with {", ".join(ONLY_FOR[repair])}.')
    if group_design is not None:
        if method not in DESIGN_METHODS:
            raise ValueError(f"group_design works only with {', '.join(DESIGN_METHODS)}.")
        designs.check(group_design)
    source = deepcopy(run.as_module(model)).float().cpu().eval()
    report: dict = {
        "method": method, "p": float(p), "repair": repair, "region": region, "seed": int(seed),
        "group_design": group_design, "params_before": _n_params(source),
    }  # fmt: skip
    if t is not None:
        report["t"] = float(t)

    if method in LEVELS:
        if repair != "none":
            raise ValueError("A quantized model is fused (no BatchNorm): use repair='none'.")
        net, count = quantize(source, method)
        report.update(quantized_convs=count, groups=[])
    elif method in _PLANS:
        net = to_split_free(source)
        ctx = {
            "method": method, "p": float(p), "seed": int(seed), "group_design": group_design,
            "region": region, "repair": repair, "t": t, "calib_ids": calib_ids,
            "calib_batch": calib_batch,
        }  # fmt: skip
        report["groups"] = merge_groups(net, ctx)
        done = [e for e in report["groups"] if not e["skipped"]]
        n_all, n_removed = sum(e["n"] for e in done), sum(e["n"] - e["k"] for e in done)
        report["removed_share"] = n_removed / n_all if n_all else 0.0
        _REPAIRS[repair](net, ctx)
    else:
        raise ValueError(f"Unknown method {method}, expected one of {methods()}.")

    net = net.float().cpu().eval()
    report["params_after"] = _n_params(net)
    report["wall_s"] = time.perf_counter() - t0
    return net, report
