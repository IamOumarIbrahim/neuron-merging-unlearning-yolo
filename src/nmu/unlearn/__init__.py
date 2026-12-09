"""Unlearning methods for YOLO detectors (spec Section 9.3).

``unlearn(model, method, flip_id, hparams, seed)`` edits a copy of the original
model and returns it (FP32, CPU, eval mode) with a record of the run. Methods:

========  ===================================================  ======================
ft        fine-tune on the retain set (``nmu.train``)           epochs, lr0
neggrad_plus  retain loss plus the bounded forget loss          alpha, epochs (lr)
scrub     teacher-student max and min passes                   m, epochs (lr, T)
ssd       Fisher-based dampening of convolution weights         alpha, lam (n_general)
========  ===================================================  ======================

Each method has a grid of four settings, ``c0`` to ``c3`` (``GRIDS``). Settings in
brackets have fixed defaults. What every method knows: the forget image IDs and
their bad labels, never the true labels.

Modules: ``losses`` (detection loss with the anchor assignment), ``loaders``
(retain and forget loaders), ``common`` (the shared optimiser loop), one module
per method, ``tune`` (the tuning protocol), ``jobs`` (one run of
``scripts/unlearn.py``: settings, model files, the run folder).
"""

from __future__ import annotations

import json
import tempfile
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from nmu.eval.run import IMGSZ
from nmu.unlearn import common, ft, loaders, neggrad, scrub, ssd
from nmu.unlearn.loaders import UnlearnData, make_loaders

__all__ = [
    "GRIDS", "METHODS", "UnlearnData", "bad_score_mean", "grid_hparams", "make_loaders",
    "resolve_hparams", "unlearn",
]  # fmt: skip

METHODS = {"ft": ft, "neggrad_plus": neggrad, "scrub": scrub, "ssd": ssd}

# Spec Section 9.3: the first factor varies slowest (c0, c1 share its first level).
GRIDS: dict[str, list[dict]] = {
    "ft": [{"epochs": e, "lr0": lr} for e in (5, 10) for lr in (1e-3, 1e-4)],
    "neggrad_plus": [{"alpha": a, "epochs": e} for a in (0.9, 0.99) for e in (2, 5)],
    "scrub": [{"m": m, "epochs": e} for m in (1, 2) for e in (3, 5)],
    "ssd": [{"alpha": a, "lam": lam} for a in (10, 50) for lam in (0.5, 1.0)],
}


def _module(method: str):
    if method not in METHODS:
        raise ValueError(f"Unknown method {method!r}. Methods: {', '.join(METHODS)}.")
    return METHODS[method]


def grid_hparams(method: str, index: int) -> dict:
    """Setting ``c<index>`` of a method's grid."""
    _module(method)
    if not 0 <= int(index) < len(GRIDS[method]):
        raise ValueError(f"Grid index must be 0 to {len(GRIDS[method]) - 1}, got {index}.")
    return dict(GRIDS[method][int(index)])


def resolve_hparams(method: str, hparams: dict) -> dict:
    """The method's defaults with ``hparams`` on top. Unknown or missing keys are errors."""
    mod = _module(method)
    allowed = set(mod.REQUIRED) | set(mod.DEFAULTS)
    unknown = sorted(set(hparams) - allowed)
    if unknown:
        raise ValueError(f"{method} has no setting {unknown}. Settings: {sorted(allowed)}.")
    missing = [k for k in mod.REQUIRED if k not in hparams]
    if missing:
        raise ValueError(f"{method} needs the settings {missing}.")
    out = {k: hparams[k] for k in mod.REQUIRED}  # grid settings first, then the fixed ones
    out.update({k: hparams.get(k, v) for k, v in mod.DEFAULTS.items()})
    return out


def unlearn(
    model,
    method: str,
    flip_id: str | None,
    hparams: dict,
    seed: int,
    *,
    data: UnlearnData | None = None,
    out_dir: Path | None = None,
    run_id: str | None = None,
    batch: int = 16,
    workers: int | None = None,
) -> tuple[torch.nn.Module, dict]:
    """Unlearn the forget set of ``flip_id`` from ``model`` (a ``.pt`` path or a module).

    The given model is never changed. ``data`` replaces the study views of the flip
    set (for tests). The whole procedure runs inside a ``RunLog`` in ``out_dir``
    (a temporary folder when None), so ``wall_s`` and ``energy_kwh`` cover it all:
    data loading, teacher and Fisher passes included, evaluation excluded.

    Returns the edited model (FP32, CPU, eval mode, no gradients) and a dict with
    ``method``, ``hparams``, ``wall_s``, ``energy_kwh``, ``steps``, ``loss_log`` (one
    row per optimiser step, custom loops only) and, for SSD, ``n_dampened``.
    """
    from nmu.eval import run as er
    from nmu.runlog import RunLog

    mod = _module(method)
    hp = resolve_hparams(method, dict(hparams))
    data = loaders.resolve_data(flip_id, data)
    net = er.as_module(model)
    job = common.Job(data=data, seed=int(seed), batch=int(batch), workers=workers, run_id=run_id)
    config = {
        "run_id": run_id, "method": method, "flip_id": flip_id, "hparams": hp, "seed": int(seed),
        "batch": int(batch), "workers": workers, "views": asdict(data),
    }  # fmt: skip
    with tempfile.TemporaryDirectory() as tmp:
        log_dir = Path(out_dir) if out_dir is not None else Path(tmp)
        with RunLog(log_dir, config):
            edited, extra = mod.run(net, hp, job)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
        segment = json.loads((log_dir / "run_log.json").read_text())["segments"][-1]
    info = {
        "method": method,
        "hparams": hp,
        "wall_s": float(segment["wall_s"]),
        "energy_kwh": segment["energy_kwh"],
        **extra,
    }
    return common.finish(edited), info


def bad_score_mean(
    model,
    flip_id: str | None = None,
    *,
    view: str | None = None,
    batch: int = 32,
    imgsz: int = IMGSZ,
) -> float:
    """Mean bad-class score on the forget boxes (the tuning protocol's forgetting number).

    For each box of ``forget_bad_<flip_id>`` (or of ``view``): the raw prediction
    matched to it (``match_boxes``, IoU >= 0.5), its score of the bad class. A box
    without a match counts 0. Uses only the bad labels. ``imgsz`` is the input size
    (640 for every study model; the small test models are trained at 320).
    """
    import nmu.eval as ne
    from nmu.eval import run as er

    if (flip_id is None) == (view is None):
        raise ValueError("Give exactly one of flip_id and view.")
    view = view or f"forget_bad_{flip_id}"
    ids = er.view_image_ids(view)
    labels, _, _, cls_bad = ne._box_table(view, ids)
    scores, _ = ne._raw_pass(
        er.as_module(model), ids, {i: labels[i][:, 1:] for i in ids}, batch, want_dets=False,
        imgsz=imgsz,
    )  # fmt: skip
    if len(cls_bad) == 0:
        return float("nan")
    picked = scores[np.arange(len(cls_bad)), cls_bad]
    return float(np.nan_to_num(picked, nan=0.0).mean())
