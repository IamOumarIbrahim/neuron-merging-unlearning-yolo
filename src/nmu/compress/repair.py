"""BatchNorm recalibration on real images (``repair="calib"``, spec Section 9.4)."""

from __future__ import annotations

import random

import torch
from torch import nn

CALIB_N = 512


def calib_ids(view_id: str, n: int = CALIB_N, seed: int = 0) -> list[str]:
    """``n`` image IDs of a view (all of them if it has fewer), a fixed sample per seed."""
    from nmu.eval import run

    ids = sorted(run.view_image_ids(view_id))
    if len(ids) <= n:
        return ids
    return sorted(random.Random(seed).sample(ids, n))


@torch.no_grad()
def recalibrate_bn(model: nn.Module, image_ids: list[str], batch: int = 32) -> None:
    """Recompute every BatchNorm's running statistics on these images, in place.

    Each BatchNorm is reset and set to a cumulative average (``momentum=None``). The
    images (letterbox only, no augmentation) go through the model in train mode
    without gradients. Then the model is set to eval mode. The original momentum is
    put back afterwards, so a later fine-tune behaves as usual. Weights do not change.
    """
    from nmu.eval import run

    if not image_ids:
        raise ValueError("BatchNorm recalibration needs at least one image.")
    bns = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    if not bns:
        raise ValueError("The model has no BatchNorm (is it fused?).")
    momenta = [m.momentum for m in bns]
    for m in bns:
        m.reset_running_stats()
        m.momentum = None
    dev = next(model.parameters()).device
    model.train()
    try:
        for _, x, _ in run._batches(list(image_ids), batch):
            model(x.to(dev).float() / 255.0)
    finally:
        for m, mom in zip(bns, momenta, strict=True):
            m.momentum = mom
        model.eval()
