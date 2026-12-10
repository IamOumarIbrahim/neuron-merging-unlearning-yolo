"""Compression: split-free conversion, coupled channel groups, the merge-plan engine,
BN-scale pruning, weight quantization, BatchNorm repair, save and load.

``compress`` is the one entry point. Plan-based methods (``bn_prune`` here, ``fold``,
``nm_silu`` and ``nm_vanilla`` from M06b) are registered with ``register(name,
plan_fn)``. A plan function is called once per group that is compressed::

    plan_fn(model, group, k, ctx) -> MergePlan

``model`` is the split-free working copy (already changed by the groups before),
``group`` a fresh ``ChannelGroup`` snapshot, ``k`` the number of channels to keep
(width floor applied) and ``ctx`` a dict with ``p``, ``seed``, ``group_design``,
``region`` and ``calib_ids``. Returning ``None`` leaves the group unchanged (it is
reported as skipped with the reason ``"plan"``).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from copy import deepcopy

from torch import nn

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
register_repair("none", _repair_none)
register_repair("calib", _repair_calib)


def _n_params(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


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
) -> tuple[nn.Module, dict]:
    """Compress a copy of ``model``. Returns the FP32 eval-mode model (CPU) and a report.

    ``model`` is a module, a ``YOLO`` object or a ``.pt`` path; it is not changed.
    Plan methods remove channels in every unprotected group of ``region`` with one
    ratio ``p``: a group keeps ``k = max(8, ceil((1 - p) n))`` channels and a group
    with ``n <= 8`` is skipped. Quantization methods (``int8``, ``int4``) ignore ``p``
    and ``region`` and allow only ``repair="none"``.
    """
    from nmu.eval import run

    t0 = time.perf_counter()
    if region not in REGIONS:
        raise ValueError(f"region must be one of {REGIONS}, got {region}.")
    if repair not in _REPAIRS:
        raise ValueError(f"Unknown repair {repair}, expected one of {sorted(_REPAIRS)}.")
    if not 0.0 <= p < 1.0:
        raise ValueError(f"p must be in [0, 1), got {p}.")
    source = deepcopy(run.as_module(model)).float().cpu().eval()
    report: dict = {
        "method": method, "p": float(p), "repair": repair, "region": region, "seed": int(seed),
        "group_design": group_design, "params_before": _n_params(source),
    }  # fmt: skip

    if method in LEVELS:
        if repair != "none":
            raise ValueError("A quantized model is fused (no BatchNorm): use repair='none'.")
        net, count = quantize(source, method)
        report.update(quantized_convs=count, groups=[])
    elif method in _PLANS:
        net = to_split_free(source)
        groups = build_groups(net)
        ctx = {
            "p": float(p), "seed": int(seed), "group_design": group_design, "region": region,
            "calib_ids": calib_ids, "calib_batch": calib_batch,
        }  # fmt: skip
        entries = []
        for group in groups:
            g = group.refresh()
            k = keep_count(g.n, p)
            entry = {"gid": g.gid, "root": g.root, "region": g.region, "n": g.n, "k": g.n,
                     "skipped": True, "reason": None}  # fmt: skip
            if region != "all" and g.region != region:
                entry["reason"] = "region"
            elif g.n <= MIN_GROUP:
                entry["reason"] = f"n<={MIN_GROUP}"
            elif k >= g.n:
                entry["reason"] = "k>=n"
            else:
                plan = _PLANS[method](net, g, k, ctx)
                if plan is None:
                    entry["reason"] = "plan"
                else:
                    apply_plan(net, g, plan)
                    entry.update(k=len(plan.keep), skipped=False)
            entries.append(entry)
        report["groups"] = entries
        _REPAIRS[repair](net, ctx)
    else:
        raise ValueError(f"Unknown method {method}, expected one of {methods()}.")

    net = net.float().cpu().eval()
    report["params_after"] = _n_params(net)
    report["wall_s"] = time.perf_counter() - t0
    return net, report
