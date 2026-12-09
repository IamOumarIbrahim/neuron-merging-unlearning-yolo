"""Shared pieces of the custom unlearning loops (NegGrad+, SCRUB) and of SSD.

Optimiser (spec Section 9.3): SGD with momentum 0.937 and Nesterov, weight decay
5e-4 on weights only (not on BatchNorm or biases), as Ultralytics builds it for
the FT baseline. No warm-up. The learning rate falls linearly from its start to
1% of it over all steps of the run. Gradients are clipped to norm 10. Mixed
precision as in Ultralytics training (FP16 autocast, gradient scaler); the
weights stay FP32. The DFL projection stays frozen, as Ultralytics keeps it.
"""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import dataclass

import torch
from torch import nn

from nmu.eval import run
from nmu.unlearn.loaders import UnlearnData

MOMENTUM = 0.937
WEIGHT_DECAY = 5e-4
LR_FINAL = 0.01  # last learning rate, as a share of the first
CLIP_NORM = 10.0
FROZEN = (".dfl",)  # parameter names Ultralytics never trains


@dataclass
class Job:
    """Everything a method needs besides the model and its settings."""

    data: UnlearnData
    seed: int
    batch: int = 16
    workers: int | None = None
    run_id: str | None = None  # FT: name of its Ultralytics run folder
    block: str = "A"
    amp: bool = True


def seed_all(seed: int) -> None:
    """Python, numpy and torch seeds and deterministic algorithms, as Ultralytics sets them."""
    run.ultralytics_ready()
    from ultralytics.utils.torch_utils import init_seeds

    init_seeds(seed, deterministic=True)


def editable_copy(model: nn.Module) -> nn.Module:
    """An FP32 copy on the GPU, in train mode, with every parameter trainable except the DFL."""
    net = deepcopy(run.as_module(model)).float().to(run.device()).train()
    for name, p in net.named_parameters():
        p.requires_grad_(not any(f in name for f in FROZEN))
    return net


def frozen_copy(model: nn.Module) -> nn.Module:
    """An FP32 eval-mode copy on the GPU without gradients (the SCRUB teacher)."""
    net = deepcopy(run.as_module(model)).float().to(run.device()).eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net


def finish(model: nn.Module) -> nn.Module:
    """The result as the methods return it: FP32, on the CPU, eval mode, no gradients."""
    model = model.float().cpu().eval()
    for p in model.parameters():
        p.requires_grad_(False)
        p.grad = None
    if hasattr(model, "criterion"):
        model.criterion = None
    return model


def build_optimizer(model: nn.Module, lr: float) -> torch.optim.SGD:
    """SGD in the three Ultralytics groups: decayed weights, BatchNorm weights, biases."""
    decay, no_decay, bias = [], [], []
    norm_types = tuple(v for k, v in nn.__dict__.items() if "Norm" in k and isinstance(v, type))
    for _, module in model.named_modules():
        for name, p in module.named_parameters(recurse=False):
            if not p.requires_grad:
                continue
            if "bias" in name:
                bias.append(p)
            elif isinstance(module, norm_types):
                no_decay.append(p)
            else:
                decay.append(p)
    groups = [
        {"params": decay, "weight_decay": WEIGHT_DECAY},
        {"params": no_decay, "weight_decay": 0.0},
        {"params": bias, "weight_decay": 0.0},
    ]
    return torch.optim.SGD(groups, lr=lr, momentum=MOMENTUM, nesterov=True)


def lr_factor(step: int, total: int) -> float:
    """1.0 at the first step, ``LR_FINAL`` at the last, linear in between."""
    if total <= 1:
        return 1.0
    return 1.0 - (1.0 - LR_FINAL) * step / (total - 1)


class Stepper:
    """Optimiser steps with the shared schedule, mixed precision and gradient clipping.

    Call ``backward`` once or more per step (each loss is backpropagated at once, so
    only one batch's graph is in memory), then ``step``.
    """

    def __init__(self, model: nn.Module, lr: float, total_steps: int, amp: bool = True):
        self.model = model
        self.lr = float(lr)
        self.total = int(total_steps)
        self.done = 0
        self.amp = bool(amp) and torch.cuda.is_available()
        self.opt = build_optimizer(model, self.lr)
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp)
        self.params = [p for p in model.parameters() if p.requires_grad]
        self.opt.zero_grad(set_to_none=True)

    def autocast(self):
        return torch.autocast("cuda", dtype=torch.float16, enabled=self.amp)

    def backward(self, loss: torch.Tensor, what: str = "loss") -> float:
        value = float(loss.detach())
        if not math.isfinite(value):
            raise FloatingPointError(f"{what} is {value} at step {self.done}: unlearning diverged.")
        self.scaler.scale(loss).backward()
        return value

    def step(self) -> float:
        """One optimiser step at this step's learning rate. Returns that learning rate."""
        lr = self.lr * lr_factor(self.done, self.total)
        for group in self.opt.param_groups:
            group["lr"] = lr
        self.scaler.unscale_(self.opt)
        torch.nn.utils.clip_grad_norm_(self.params, max_norm=CLIP_NORM)
        self.scaler.step(self.opt)
        self.scaler.update()
        self.opt.zero_grad(set_to_none=True)
        self.done += 1
        return lr


def to_device(batch: dict, dev: torch.device | None = None) -> dict:
    """A loader batch on the GPU: images as floats in [0, 1], targets as they are."""
    dev = dev or run.device()
    out = {k: batch[k].to(dev, non_blocking=True) for k in ("batch_idx", "cls", "bboxes")}
    out["img"] = batch["img"].to(dev, non_blocking=True).float() / 255
    return out
