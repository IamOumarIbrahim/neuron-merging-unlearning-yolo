"""FT: fine-tune the original model on the retain set (spec Section 9.3).

Uses ``nmu.train.train_module`` (the Ultralytics trainer on the given module) with
the shared recipe and these overrides: SGD, ``lr0`` from the grid, ``lrf`` 0.01,
no warm-up, no mosaic (``close_mosaic = epochs``), batch 16 and ``nbs`` 16 (one
optimiser step per batch). The result is the trainer's EMA model in FP32.

Ultralytics validates after the last epoch whatever ``val`` says. That is
evaluation, not unlearning, so FT validates on a 16-image view (``ft-val16``) to
keep its cost near zero. The FT run folder (``runs/<block>/<run_id>/``) keeps
Ultralytics' own log. Its weights are deleted, because the unlearned model is
saved by the caller.
"""

from __future__ import annotations

import math
import shutil
import tempfile
import uuid
from copy import deepcopy
from pathlib import Path

import yaml
from torch import nn

from nmu import paths
from nmu import train as nt
from nmu.eval import run as er
from nmu.unlearn import common

DEFAULTS: dict = {}
REQUIRED = ("epochs", "lr0")
VAL_VIEW, VAL_IMAGES = "ft-val16", 16


def _data_yaml(retain_view: str, folder: Path) -> Path:
    """Dataset file: train on the retain view, validate on the 16-image view."""
    from nmu import views
    from nmu.data import voc

    views.ensure_view(VAL_VIEW, voc.split_ids("val")[:VAL_IMAGES], None, val_view=VAL_VIEW)
    root = paths.views_dir()
    cfg = {
        "train": str(root / retain_view / "images"),
        "val": str(root / VAL_VIEW / "images"),
        "nc": len(voc.CLASS_NAMES),
        "names": list(voc.CLASS_NAMES),
    }
    path = folder / f"{retain_view}-ft.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


def run(model: nn.Module, hp: dict, job: common.Job) -> tuple[nn.Module, dict]:
    epochs, lr0 = int(hp["epochs"]), float(hp["lr0"])
    if epochs < 1 or lr0 <= 0:
        raise ValueError(f"FT needs epochs >= 1 and lr0 > 0, got {hp}.")
    from nmu.unlearn import loaders

    loaders.check_disjoint(job.data)
    temporary = job.run_id is None
    run_id = job.run_id or f"tmp-ft-{uuid.uuid4().hex[:12]}"
    nt.remove_run(job.block, run_id)  # always a fresh run: the time must be the real time
    work = deepcopy(er.as_module(model)).float()  # train_module trains in place
    overrides = {
        "optimizer": "SGD", "lr0": lr0, "lrf": common.LR_FINAL, "warmup_epochs": 0,
        "close_mosaic": epochs, "batch": job.batch, "nbs": job.batch, "imgsz": job.data.imgsz,
        "val": False, "amp": job.amp,
    }  # fmt: skip
    if job.workers is not None:
        overrides["workers"] = job.workers
    with tempfile.TemporaryDirectory() as tmp:
        data_yaml = _data_yaml(job.data.retain_view, Path(tmp))
        trained = nt.train_module(run_id, work, data_yaml, job.seed, epochs, job.block, **overrides)
    out = deepcopy(trained).float()
    n_retain = len(er.view_image_ids(job.data.retain_view))
    folder = nt.run_dir(job.block, run_id)
    if temporary:
        nt.remove_run(job.block, run_id)
    else:
        shutil.rmtree(folder / "weights", ignore_errors=True)
    return out, {"steps": epochs * math.ceil(n_retain / job.batch)}
