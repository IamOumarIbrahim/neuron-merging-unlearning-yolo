"""The recovery fine-tune after compression (spec Section 9.4, 5 epochs)."""

from __future__ import annotations

from copy import deepcopy

from torch import nn

# Spec Section 9.4. ``nbs`` equals ``batch``: with Ultralytics' default ``nbs=64`` a
# short fine-tune takes only one optimiser step per 64 images (M04 report, point 3).
RECOVER_ARGS = {
    "optimizer": "SGD", "lr0": 1e-3, "lrf": 0.01, "warmup_epochs": 0, "close_mosaic": 5,
    "batch": 16, "nbs": 16,
}  # fmt: skip


def recover(
    model: nn.Module,
    view: str,
    run_id: str,
    seed: int,
    epochs: int = 5,
    block: str | None = None,
    **overrides,
) -> nn.Module:
    """Fine-tune a copy of ``model`` on ``view`` and return it (FP32, same widths).

    The run folder is ``runs/<block>/<run_id>``. ``block`` defaults to the part of
    ``run_id`` before the first ``-`` (``B-yolo11n-...`` goes to block ``B``).
    ``overrides`` change the recipe (tests use a smaller batch).
    """
    from nmu import paths
    from nmu.train import train_module

    data = paths.views_dir() / f"{view}.yaml"
    if not data.is_file():
        raise FileNotFoundError(f"View {view} has no dataset file.")
    block = block or run_id.split("-", 1)[0]
    args = {**RECOVER_ARGS, **overrides}
    if "batch" in overrides and "nbs" not in overrides:
        args["nbs"] = args["batch"]
    net = deepcopy(model).float()
    out = train_module(run_id, net, data, seed, epochs, block, **args)
    return out.float().eval()
