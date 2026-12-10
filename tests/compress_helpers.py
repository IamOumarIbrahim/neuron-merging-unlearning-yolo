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


@torch.no_grad()
def duplicate_channel(model: torch.nn.Module, g, i: int, j: int, consumers: bool = True) -> None:
    """Make root channel j an exact copy of channel i in every producer of group g.

    With ``consumers``, j's outgoing weights also become a copy of i's, so the two
    channels have identical Fold feature rows (merging them stays exact: the merged
    channel's outgoing weights are the sum of both).
    """
    for name, kind, imap in g.producers:
        m = model.get_submodule(name)
        li, lj = imap[i][0], imap[j][0]
        tensors = [m.weight, m.bias]
        if kind == "bn":
            tensors += [m.running_mean, m.running_var]
        for t in tensors:
            if t is not None:
                t[lj] = t[li]
    if consumers:
        for name, imap in g.consumers:
            w = model.get_submodule(name).weight
            for li, lj in zip(imap[i], imap[j], strict=True):
                w[:, lj] = w[:, li]


def double_model(name: str, imgsz: int = 320):
    """The converted COCO model in float64 and its groups (exactness tests)."""
    from nmu.compress.convert import to_split_free
    from nmu.compress.groups import build_groups

    model = to_split_free(coco_model(name)).double().eval()
    return model, build_groups(model, imgsz=imgsz)


def x64(seed: int = 0, imgsz: int = 320) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(2, 3, imgsz, imgsz, generator=g, dtype=torch.float64)


def head_group(groups, single_producer: bool = True):
    """A head group (with one producer convolution when asked)."""
    for g in groups:
        if g.region == "head" and (not single_producer or len(g.conv_producers()) == 1):
            return g
    raise AssertionError("no head group")


def state_equal(a: torch.nn.Module, b: torch.nn.Module) -> bool:
    sa, sb = a.state_dict(), b.state_dict()
    return sa.keys() == sb.keys() and all(torch.equal(sa[k], sb[k]) for k in sa)
