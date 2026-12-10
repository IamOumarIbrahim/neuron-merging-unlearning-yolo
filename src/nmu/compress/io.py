"""Save and load compressed models in a format ``YOLO(path)`` reads."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import torch
from torch import nn


def save_model(model: nn.Module, path: Path, report: dict | None = None) -> None:
    """Save an FP32 copy as ``{"model": module, "train_args": {}, "nmu": report}``.

    Written to a temporary file and then renamed. ``YOLO(path)``,
    ``nmu.eval.run.as_module`` and ``scripts/evaluate.py`` load it with the
    compressed widths.
    """
    net = deepcopy(model).float().cpu().eval()
    for p in net.parameters():
        p.requires_grad_(False)
        p.grad = None
    for attr in ("criterion", "pt_path"):
        if hasattr(net, attr):
            setattr(net, attr, None)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save({"model": net, "train_args": {}, "nmu": report}, tmp)
    tmp.replace(path)


def load_model(path: Path) -> nn.Module:
    """The model in a saved file, FP32, eval mode, on the CPU."""
    from nmu.eval import run

    return run.as_module(Path(path)).float().cpu().eval()


def load_report(path: Path) -> dict | None:
    """The compression report stored by ``save_model`` (``None`` if there is none)."""
    ckpt = torch.load(Path(path), map_location="cpu", weights_only=False)
    return ckpt.get("nmu") if isinstance(ckpt, dict) else None
