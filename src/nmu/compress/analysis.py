"""Projection report for hypothesis H3.3 (spec Section 9.8).

How much of a weight update ``Delta`` (for example unlearning: ``U(theta_o) - theta_o``)
does Fold remove? For each group and producer convolution, ``Delta`` holds the
BN-folded weight rows ``a`` of the new model minus those of the reference model
(``n x d``, root channel order). ``P Delta`` replaces every row by the mean row of its
Fold cluster. The removed share is ``1 - |P Delta|^2 / |Delta|^2``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch import nn

COLUMNS = ["gid", "region", "producer", "n", "k", "delta_norm2", "removed_share", "ari"]


def labels_from_members(members: list[list[int]], n: int) -> np.ndarray:
    labels = np.full(n, -1, dtype=np.int64)
    for c, mem in enumerate(members):
        labels[mem] = c
    if (labels < 0).any():
        raise ValueError("Every channel must be in a cluster.")
    return labels


def fold_clusters(model, p: float, seed: int = 0, repair: str = "none") -> dict[int, np.ndarray]:
    """Cluster labels per group id, exactly as ``compress(model, "fold", p, repair, seed)``.

    Groups that are not merged (skipped) are missing. ``repair`` matters only for
    ``"ar"``: its factor changes merged rows, which can be consumer weights of a later
    group (``"none"`` and ``"calib"`` give the same clusters).
    """
    from copy import deepcopy

    from nmu.compress import merge_groups
    from nmu.compress.convert import to_split_free
    from nmu.eval import run

    net = to_split_free(deepcopy(run.as_module(model)).float().cpu().eval())
    ctx = {"method": "fold", "p": float(p), "seed": int(seed), "group_design": None,
           "region": "all", "repair": repair, "t": None, "calib_ids": None}  # fmt: skip
    out: dict[int, np.ndarray] = {}

    def record(g, plan):
        out[g.gid] = labels_from_members(plan.members, g.n)

    merge_groups(net, ctx, on_plan=record)
    return out


def removed_share(delta: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """``(|Delta|^2, 1 - |P Delta|^2 / |Delta|^2)``; the share is NaN when ``Delta = 0``."""
    delta = np.asarray(delta, dtype=np.float64).reshape(len(labels), -1)
    total = float((delta * delta).sum())
    if total == 0.0:
        return 0.0, float("nan")
    kept = 0.0
    for c in np.unique(labels):
        rows = delta[labels == c]
        mean = rows.mean(0)
        kept += len(rows) * float(mean @ mean)
    return total, 1.0 - kept / total


def _folded_rows(model: nn.Module, group, conv_name: str) -> np.ndarray:
    from nmu.compress.engine import folded_affine

    conv = model.get_submodule(conv_name)
    bn_name = group.bn_of(conv_name)
    bn = model.get_submodule(bn_name) if bn_name else None
    a, _ = folded_affine(conv, bn)
    rows = [r[0] for r in group.producer_map(conv_name)]
    return a.double()[rows].flatten(1).numpy()


def projection_report(
    model_ref, model_new, p: float, seed: int = 0, repair: str = "none"
) -> pd.DataFrame:
    """One row per group and producer convolution (columns ``COLUMNS``).

    Both models have the same unmerged architecture. ``model_new`` is clustered
    exactly as ``fold`` would at ``p`` and ``seed`` (default design), and so is
    ``model_ref`` for ``ari``, the adjusted Rand index of the two clusterings. Groups
    that Fold skips are listed with ``k = n`` (every channel its own cluster, so
    nothing is removed).
    """
    from sklearn.metrics import adjusted_rand_score

    from nmu.compress.convert import to_split_free
    from nmu.compress.groups import build_groups
    from nmu.eval import run

    ref = to_split_free(run.as_module(model_ref)).double().cpu().eval()
    new = to_split_free(run.as_module(model_new)).double().cpu().eval()
    lab_new = fold_clusters(model_new, p, seed, repair)
    lab_ref = fold_clusters(model_ref, p, seed, repair)
    groups_ref = {g.gid: g for g in build_groups(ref)}
    rows = []
    with torch.no_grad():
        for g in build_groups(new):
            gr = groups_ref[g.gid]
            if gr.root != g.root or gr.n != g.n or gr.conv_producers() != g.conv_producers():
                raise ValueError(f"Group {g.gid} differs between the two models.")
            identity = np.arange(g.n)
            ln = lab_new.get(g.gid, identity)
            lr = lab_ref.get(g.gid, identity)
            ari = float(adjusted_rand_score(lr, ln))
            k = len(np.unique(ln))
            for conv_name in g.conv_producers():
                delta = _folded_rows(new, g, conv_name) - _folded_rows(ref, gr, conv_name)
                norm2, share = removed_share(delta, ln)
                rows.append({"gid": g.gid, "region": g.region, "producer": conv_name, "n": g.n,
                             "k": k, "delta_norm2": norm2, "removed_share": share,
                             "ari": ari})  # fmt: skip
    return pd.DataFrame(rows, columns=COLUMNS)
