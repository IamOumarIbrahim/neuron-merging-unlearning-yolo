"""Compression baselines that need no merging maths (spec Section 9.5).

* BN-scale pruning: in each group, remove the channels with the smallest score,
  where the score of a channel is the sum of its absolute BatchNorm scales
  ``|gamma|`` over every producer of the group. No compensation.
* Weight quantization: fuse BatchNorm into the convolutions, then per-output-channel
  symmetric round-to-nearest of every convolution weight except the DFL layer.
  Simulated: the dequantized FP32 weights are stored. Biases stay FP32.
"""

from __future__ import annotations

from copy import deepcopy

import torch
from torch import nn

from nmu.compress.engine import MergePlan
from nmu.compress.groups import ChannelGroup

LEVELS = {"int8": 127, "int4": 7}  # top quantization level: values -L .. L


def bn_scores(model: nn.Module, group: ChannelGroup) -> torch.Tensor:
    """Score per root channel: sum of |gamma| over the group's BatchNorm producers."""
    score = torch.zeros(group.n, dtype=torch.float64)
    found = False
    for name, kind, imap in group.producers:
        if kind != "bn":
            continue
        found = True
        gamma = model.get_submodule(name).weight.detach().abs().double().cpu()
        score += gamma[[r[0] for r in imap]]
    if not found:
        raise ValueError(f"Group {group.gid} has no BatchNorm (is the model fused?).")
    return score


def bn_prune_plan(model: nn.Module, group: ChannelGroup, k: int, ctx: dict) -> MergePlan:
    """Keep the ``k`` channels with the largest BN-scale score (ties: lower index kept)."""
    score = bn_scores(model, group)
    order = sorted(range(group.n), key=lambda i: (-float(score[i]), i))
    return MergePlan.prune(order[:k])


def _dfl_convs(model: nn.Module) -> set[int]:
    from ultralytics.nn.modules.block import DFL

    return {id(c) for m in model.modules() if isinstance(m, DFL) for c in m.modules()}


@torch.no_grad()
def quantize_weight(w: torch.Tensor, top: int) -> torch.Tensor:
    """Symmetric per-output-channel round-to-nearest, dequantized (scale = max|w| / top)."""
    flat = w.reshape(w.shape[0], -1)
    scale = flat.abs().amax(dim=1) / top
    safe = torch.where(scale > 0, scale, torch.ones_like(scale))
    q = torch.clamp(torch.round(flat / safe[:, None]), -top, top) * safe[:, None]
    q[scale == 0] = 0.0
    return q.reshape_as(w)


def quantize(model: nn.Module, method: str) -> tuple[nn.Module, int]:
    """A fused, weight-quantized FP32 copy of ``model`` and the number of quantized convs."""
    if method not in LEVELS:
        raise ValueError(f"Unknown quantization {method}, expected one of {sorted(LEVELS)}.")
    top = LEVELS[method]
    net = deepcopy(model).float().cpu().eval()
    net = net.fuse(verbose=False)  # BatchNorm folded first, so no scale rescales the levels
    skip = _dfl_convs(net)
    count = 0
    for m in net.modules():
        if isinstance(m, nn.Conv2d) and id(m) not in skip:
            m.weight.data = quantize_weight(m.weight.data, top)
            count += 1
    return net, count
