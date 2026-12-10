"""The merge-plan engine: apply one ``MergePlan`` to one coupled channel group.

A plan says, for one group of ``n`` channels (root indices ``0 .. n-1``):

* ``keep``: the kept channel of each cluster (``k`` clusters).
* ``members``: the channels merged into each kept channel, the kept one first.
  Channels in no cluster are removed without compensation.
* ``producer_rows`` (optional): new incoming weights of each kept channel, per
  producer convolution, in BN-folded form (see ``ProducerRows`` below). ``None``
  leaves every producer as it is.
* ``consumer_coef``: for each cluster and member, the factor that multiplies that
  member's outgoing weights before they are added to the kept channel's outgoing
  weights. The kept channel's own factor is 1. ``None`` means 1 for every member.

``apply_plan`` writes the producers, adds the scaled outgoing weights in every
consumer (in every copy, for a concat or SPPF consumer), then removes the other
channels through Torch-Pruning, so every coupled layer changes together.

``ProducerRows`` (one entry of ``producer_rows``, keyed by the producer convolution's
module name, rows in cluster order)::

    {"weight": Tensor[k, in / groups, kh, kw],   # BN-folded incoming weights
     "bias":   Tensor[k],                        # BN-folded bias
     "bn":     {"weight": Tensor[k], "bias": Tensor[k], "running_var": Tensor[k]},  # optional
     "write":  list[bool] of length k}  # optional: False leaves that row untouched

The folded map of a convolution followed by BatchNorm is ``W_f = s W`` and
``b_f = s (b - mu) + beta`` with ``s = gamma / sqrt(var + eps)``. The engine stores
the rows so that the folded map is exactly ``(W_f, b_f)``: it keeps the BatchNorm's
``gamma``, ``beta`` and ``running_var`` (or takes them from ``"bn"``), sets the
convolution weight to ``W_f / s`` and solves for ``running_mean``.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from nmu.compress.groups import ChannelGroup


@dataclass
class MergePlan:
    keep: list[int]
    members: list[list[int]]
    producer_rows: dict | None = None
    consumer_coef: list[list[float]] | None = None

    @classmethod
    def prune(cls, keep: list[int]) -> MergePlan:
        """Keep these channels, remove the rest, no compensation."""
        keep = sorted(int(i) for i in keep)
        return cls(keep=keep, members=[[i] for i in keep], producer_rows=None,
                   consumer_coef=[[1.0] for _ in keep])  # fmt: skip

    def removed(self, n: int) -> list[int]:
        kept = set(self.keep)
        return [i for i in range(n) if i not in kept]

    def check(self, n: int) -> None:
        if len(self.keep) != len(self.members):
            raise ValueError("keep and members must have one entry per cluster.")
        if not self.keep:
            raise ValueError("A plan must keep at least one channel.")
        seen: set[int] = set()
        for q, mem in zip(self.keep, self.members, strict=True):
            if not mem or mem[0] != q:
                raise ValueError(f"Cluster of {q}: the kept channel must be the first member.")
            for i in mem:
                if not 0 <= i < n:
                    raise ValueError(f"Channel {i} is outside the group (n = {n}).")
                if i in seen:
                    raise ValueError(f"Channel {i} is in two clusters.")
                seen.add(i)
        cc = self.consumer_coef
        if cc is not None and (
            len(cc) != len(self.members)
            or any(len(c) != len(m) for c, m in zip(cc, self.members, strict=True))
        ):
            raise ValueError("consumer_coef must have one factor per cluster member.")


# ---------------------------------------------------------------------------
# BN-folded producer weights
# ---------------------------------------------------------------------------


def _bn_scale(bn: nn.BatchNorm2d) -> torch.Tensor:
    return bn.weight / torch.sqrt(bn.running_var + bn.eps)


@torch.no_grad()
def folded_affine(conv: nn.Conv2d, bn: nn.BatchNorm2d | None) -> tuple[torch.Tensor, torch.Tensor]:
    """The BN-folded weight and bias of every output channel of ``conv`` (+ ``bn``)."""
    w = conv.weight.detach().clone()
    b = conv.bias.detach().clone() if conv.bias is not None else torch.zeros_like(w[:, 0, 0, 0])
    if bn is None:
        return w, b
    s = _bn_scale(bn)
    return w * s.view(-1, 1, 1, 1), s * (b - bn.running_mean) + bn.bias


@torch.no_grad()
def write_folded(
    conv: nn.Conv2d,
    bn: nn.BatchNorm2d | None,
    rows: list[int],
    weight: torch.Tensor,
    bias: torch.Tensor,
    bn_values: dict | None = None,
) -> None:
    """Store BN-folded ``(weight, bias)`` in output channels ``rows`` of ``conv`` (+ ``bn``)."""
    idx = torch.as_tensor(rows, dtype=torch.long, device=conv.weight.device)
    weight = weight.to(conv.weight)
    bias = bias.to(conv.weight)
    if tuple(weight.shape[1:]) != tuple(conv.weight.shape[1:]) or weight.shape[0] != len(rows):
        raise ValueError(
            f"Rows of shape {tuple(weight.shape)} do not fit {len(rows)} rows of "
            f"{tuple(conv.weight.shape)}."
        )
    if bn is None:
        conv.weight[idx] = weight
        if conv.bias is None:
            if torch.any(bias != 0):
                raise ValueError("A convolution without bias or BatchNorm cannot take a bias.")
        else:
            conv.bias[idx] = bias
        return
    for key in ("weight", "bias", "running_var"):
        if bn_values and key in bn_values:
            getattr(bn, key)[idx] = torch.as_tensor(bn_values[key]).to(conv.weight)
    gamma = bn.weight[idx]
    tiny = gamma.abs() < 1e-12  # a dead channel: give it a usable scale
    if torch.any(tiny):
        bn.weight[idx[tiny]] = 1.0
    s = _bn_scale(bn)[idx]
    conv.weight[idx] = weight / s.view(-1, 1, 1, 1)
    b0 = conv.bias[idx] if conv.bias is not None else torch.zeros_like(s)
    bn.running_mean[idx] = b0 - (bias - bn.bias[idx]) / s


# ---------------------------------------------------------------------------
# Applying a plan
# ---------------------------------------------------------------------------


@torch.no_grad()
def _write_producers(model: nn.Module, group: ChannelGroup, plan: MergePlan) -> None:
    rows_by_conv = plan.producer_rows or {}
    convs = set(group.conv_producers())
    for name, rows in rows_by_conv.items():
        if name not in convs:
            raise KeyError(f"{name} is not a producer convolution of group {group.gid}.")
        conv = model.get_submodule(name)
        bn_name = group.bn_of(name)
        bn = model.get_submodule(bn_name) if bn_name else None
        imap = group.producer_map(name)
        local = [imap[q][0] for q in plan.keep]
        write = rows.get("write")
        if write is None:
            write_folded(conv, bn, local, rows["weight"], rows["bias"], rows.get("bn"))
            continue
        if len(write) != len(plan.keep):
            raise ValueError(f"write mask of {name} needs one entry per cluster.")
        sel = [c for c, w in enumerate(write) if w]  # rows not selected stay untouched
        if sel:
            bn_values = {key: torch.as_tensor(v)[sel] for key, v in (rows.get("bn") or {}).items()}
            write_folded(conv, bn, [local[c] for c in sel], rows["weight"][sel],
                         rows["bias"][sel], bn_values or None)  # fmt: skip


@torch.no_grad()
def _add_consumers(model: nn.Module, group: ChannelGroup, plan: MergePlan) -> None:
    coefs = plan.consumer_coef or [[1.0] * len(m) for m in plan.members]
    for name, imap in group.consumers:
        conv = model.get_submodule(name)
        w = conv.weight
        src = w.detach().clone()  # members are read from the unchanged weights
        for mem, cf in zip(plan.members, coefs, strict=True):
            q = mem[0]
            for m, a in zip(mem[1:], cf[1:], strict=True):
                if a == 0.0:
                    continue
                for lq, lm in zip(imap[q], imap[m], strict=True):
                    w[:, lq] += a * src[:, lm]


def apply_plan(model: nn.Module, group: ChannelGroup, plan: MergePlan) -> None:
    """Apply ``plan`` to ``group`` of ``model`` in place, then remove the extra channels.

    ``group`` must come from ``build_groups(model)`` (the same model object).
    """
    if group.handle.dg.model is not model:
        raise ValueError("The group was built on another model object.")
    g = group.refresh()
    plan.check(g.n)
    _write_producers(model, g, plan)
    _add_consumers(model, g, plan)
    removed = plan.removed(g.n)
    if removed:
        tg = g.tp_group(removed)
        if not g.handle.dg.check_pruning_group(tg):
            raise RuntimeError(f"Torch-Pruning refuses to remove {len(removed)} channels of group "
                               f"{g.gid}.")  # fmt: skip
        tg.prune()
