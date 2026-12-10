"""Rewrite C2f and C3k2 blocks into exactly equivalent split-free blocks."""

from __future__ import annotations

from copy import deepcopy

import torch
from torch import nn

from nmu.compress.modules import C2fSplit

# Attributes that Ultralytics' ``DetectionModel._predict_once`` and ``info`` read on
# every top-level layer.
LAYER_ATTRS = ("f", "i", "type", "np")


def _half(conv_block: nn.Module, rows: slice) -> nn.Module:
    """A copy of an Ultralytics ``Conv`` block that keeps only the output ``rows``."""
    half = deepcopy(conv_block)
    conv, bn = half.conv, getattr(half, "bn", None)
    out = len(range(*rows.indices(conv.out_channels)))
    new = nn.Conv2d(
        conv.in_channels, out, conv.kernel_size, conv.stride, conv.padding, conv.dilation,
        conv.groups, conv.bias is not None, conv.padding_mode,
    )  # fmt: skip
    if conv.groups != 1:
        raise NotImplementedError("Grouped first convolution in C2f is not supported.")
    with torch.no_grad():
        new.weight.copy_(conv.weight[rows])
        if conv.bias is not None:
            new.bias.copy_(conv.bias[rows])
    new.to(conv.weight.device, conv.weight.dtype)
    half.conv = new
    if bn is not None:
        nb = nn.BatchNorm2d(out, eps=bn.eps, momentum=bn.momentum, affine=bn.affine,
                            track_running_stats=bn.track_running_stats)  # fmt: skip
        with torch.no_grad():
            nb.weight.copy_(bn.weight[rows])
            nb.bias.copy_(bn.bias[rows])
            nb.running_mean.copy_(bn.running_mean[rows])
            nb.running_var.copy_(bn.running_var[rows])
            nb.num_batches_tracked.copy_(bn.num_batches_tracked)
        nb.to(bn.weight.device, bn.weight.dtype)
        nb.train(bn.training)
        half.bn = nb
    return half


def _split_free(block: nn.Module) -> C2fSplit:
    c = block.cv1.conv.out_channels // 2
    if 2 * c != block.cv1.conv.out_channels:
        raise ValueError("C2f first convolution has an odd number of channels.")
    new = C2fSplit(
        _half(block.cv1, slice(0, c)), _half(block.cv1, slice(c, 2 * c)),
        deepcopy(block.cv2), deepcopy(block.m),
    )  # fmt: skip
    for attr in LAYER_ATTRS:
        if hasattr(block, attr):
            setattr(new, attr, getattr(block, attr))
    new.train(block.training)
    return new


def _is_c2f(module: nn.Module) -> bool:
    from ultralytics.nn.modules.block import C2f

    # C3k2 subclasses C2f. Other C2f variants (C2fAttn, C2fPSA, ...) have other forwards.
    return type(module).__name__ in ("C2f", "C3k2") and isinstance(module, C2f)


def _replace(parent: nn.Module) -> None:
    for name, child in parent.named_children():
        if _is_c2f(child):
            _replace(child)  # nested C2f inside m (not in v8/11 "n", but harmless)
            setattr(parent, name, _split_free(child))
        else:
            _replace(child)


def to_split_free(model: nn.Module) -> nn.Module:
    """A deep copy of ``model`` where every C2f and C3k2 is a ``C2fSplit``.

    The copy computes exactly the same function. The original is not changed.
    """
    new = deepcopy(model)
    _replace(new)
    return new
