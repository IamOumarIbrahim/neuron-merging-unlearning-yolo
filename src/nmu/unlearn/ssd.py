"""Selective Synaptic Dampening for detection (spec Section 9.3, after Foster et al., U2).

Diagonal Fisher importance: the mean over batches of the squared gradient of the
YOLO loss (box + class + DFL, Ultralytics gains, batch mean). Once over
``n_general`` (2,000) training images, sampled with the seed from the original
model's training view (so forget images keep their bad labels), and once over all
forget images (bad labels). Batch 16, letterbox only, no augmentation, the model
in eval mode (BatchNorm uses and keeps its running statistics), FP32 and
deterministic GPU kernels.

Then every convolution weight element with ``I_forget > alpha * I_all`` is
multiplied by ``min(lam * I_all / I_forget, 1)``. Nothing else changes.
"""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import torch
from torch import nn

from nmu.eval import run as er
from nmu.unlearn import common
from nmu.unlearn.loaders import UnlearnData
from nmu.unlearn.losses import DetLoss

DEFAULTS = {"n_general": 2000}
REQUIRED = ("alpha", "lam")


def conv_weights(model: nn.Module) -> dict[str, nn.Parameter]:
    """``{state_dict key: weight}`` of every ``nn.Conv2d``, the fixed DFL convolution excluded."""
    return {
        f"{name}.weight": m.weight
        for name, m in model.named_modules()
        if isinstance(m, nn.Conv2d) and not any(f in name for f in common.FROZEN)
    }


def general_ids(data: UnlearnData, seed: int, n: int) -> list[str]:
    """``n`` training-view images drawn without replacement with ``seed`` (sorted)."""
    ids = er.view_image_ids(data.train_view)
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(ids), size=min(int(n), len(ids)), replace=False)
    return [ids[i] for i in sorted(pick)]


def _fisher(net, det: DetLoss, weights: dict, view: str, ids: list[str], batch: int, imgsz: int):
    """Mean over batches of squared gradients, and the number of batches."""
    dev = er.device()
    labels = [er.view_labels(view, i) for i in ids]
    acc = {k: torch.zeros_like(w) for k, w in weights.items()}
    n_batches = 0
    for start, x, lbs in er._batches(ids, batch, imgsz):
        targets = er._loss_targets(labels[start : start + len(lbs)], lbs, dev)
        net.zero_grad(set_to_none=True)
        preds = net(x.to(dev).float() / 255)
        loss = sum(det.yolo_parts(preds, targets).values())  # batch mean
        loss.backward()
        for k, w in weights.items():
            if w.grad is not None:
                acc[k] += w.grad.detach() ** 2
        n_batches += 1
    net.zero_grad(set_to_none=True)
    if n_batches == 0:
        raise ValueError(f"No images in {view}.")
    return {k: v / n_batches for k, v in acc.items()}, n_batches


def importances(
    model: nn.Module, data: UnlearnData, seed: int, batch: int = 16, n_general: int = 2000
) -> tuple[dict, dict]:
    """(I_all, I_forget): per convolution weight, on the GPU. The model is not changed."""
    imp_all, imp_forget, _ = _importances(model, data, seed, batch, n_general)
    return imp_all, imp_forget


def _importances(model, data: UnlearnData, seed: int, batch: int, n_general: int):
    net = deepcopy(er.as_module(model)).float().to(er.device()).eval()
    weights = conv_weights(net)
    for p in net.parameters():
        p.requires_grad_(False)
    for w in weights.values():
        w.requires_grad_(True)
    det = DetLoss(net)
    with er.deterministic():
        imp_all, nb_all = _fisher(
            net, det, weights, data.train_view, general_ids(data, seed, n_general), batch, data.imgsz
        )
        imp_forget, nb_forget = _fisher(
            net, det, weights, data.forget_view, data.forget_ids(), batch, data.imgsz
        )
    return imp_all, imp_forget, nb_all + nb_forget


@torch.no_grad()
def dampen(model: nn.Module, imp_all: dict, imp_forget: dict, alpha: float, lam: float) -> int:
    """Dampen the selected convolution-weight elements of ``model`` in place. Returns how many."""
    n = 0
    for key, w in conv_weights(model).items():
        f = imp_forget[key].to(w.device)
        g = imp_all[key].to(w.device)
        mask = f > alpha * g
        factor = torch.where(mask, (lam * g / f.clamp(min=torch.finfo(f.dtype).tiny)).clamp(max=1), 1)
        w.copy_(torch.where(mask, w * factor, w))
        n += int(mask.sum())
    return n


def run(model: nn.Module, hp: dict, job: common.Job) -> tuple[nn.Module, dict]:
    alpha, lam = float(hp["alpha"]), float(hp["lam"])
    if alpha <= 0 or lam < 0:
        raise ValueError(f"SSD needs alpha > 0 and lam >= 0, got {hp}.")
    imp_all, imp_forget, n_batches = _importances(
        model, job.data, job.seed, job.batch, int(hp["n_general"])
    )
    net = deepcopy(er.as_module(model)).float().to(er.device()).eval()
    n = dampen(net, imp_all, imp_forget, alpha, lam)
    total = sum(w.numel() for w in conv_weights(net).values())
    return net, {"steps": n_batches, "n_dampened": n, "n_conv_weights": total}

