"""Shared helpers for the M06a compression tests."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from nmu import paths

MODELS = ("yolov8n", "yolo11n")


def coco_model(name: str) -> torch.nn.Module:
    """The official COCO-pretrained model as an FP32 eval-mode module on the CPU."""
    from ultralytics import YOLO

    paths.setup_ultralytics()
    return YOLO(paths.pretrained(f"{name}.pt")).model.float().eval()


def smoke_path(name: str = "yolo11n") -> Path:
    path = paths.runs_dir() / "smoke" / f"smoke-{name}" / "weights" / "last.pt"
    if not path.is_file():
        pytest.skip("M04 smoke run missing: pixi run python scripts/train.py --smoke")
    return path


def smoke_model(name: str = "yolo11n") -> torch.nn.Module:
    from nmu.eval import run

    return run.as_module(smoke_path(name)).float().eval()


def outputs(model: torch.nn.Module, x: torch.Tensor) -> list[torch.Tensor]:
    """Decoded predictions and the raw box and class maps, in eval mode, no gradients."""
    model.eval()
    with torch.no_grad():
        y, raw = model(x)
    return [y, raw["boxes"], raw["scores"]]


def max_diff(a: list[torch.Tensor], b: list[torch.Tensor]) -> float:
    return max(float((u - v).abs().max()) for u, v in zip(a, b, strict=True))


def n_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
