"""A small fake data root for the analysis tests (hand-written result files, no models).

``build(root)`` writes, for ``yolov8n`` at the headline setting (class-confusion 10%,
seeds 0 to 4):

* block T: original and retraining runs (``run_log.json``, ``metrics.json``, ``DONE``)
  with their evaluations (``metrics.json``, ``boxes.npz``, ``DONE``);
* block A: the four unlearning methods (wall time 10% of the retraining run's);
* block K: Fold-AR at p = 0.5 (``strong``) of every unlearned, retraining and original
  model, and BN-scale pruning and Fold-AR at p = 0.2 of the original (seeds 0 to 2);
* block L: the unmerged architecture; a projection report for seed 0;
* a duplicate copy of one block A run with an older ``DONE`` and another BLP, a tuning
  folder, a folder whose name is not a model ID and an unfinished training run.

Every BLP in a ``metrics.json`` is computed from the ``boxes.npz`` next to it, so the
image-level bootstrap and the logged values agree. ``EXPECT`` holds the numbers the
tests check.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

MODEL = "yolov8n"
SEEDS = range(5)
METHODS = ("ft", "neggrad_plus", "scrub", "ssd")
RATIOS = {MODEL: {"mild": 0.3, "strong": 0.5}}
N_IMG = 400

# Planned BLP (share) per model kind; per-seed noise is added.
BLP = {"original": 0.60, "retrain": 0.10, "ft": 0.30, "neggrad_plus": 0.25, "scrub": 0.28,
       "ssd": 0.20, "c_retrain": 0.12, "c_unlearned_extra": 0.08, "c_original": 0.58}  # fmt: skip
EXPECT: dict = {}


def _flip(seed: int) -> str:
    return f"confusion_r10_s{seed}"


def _write(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2))


def _done(folder: Path, mtime: float | None = None) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "DONE").write_text("ok\n")
    if mtime is not None:
        os.utime(folder / "DONE", (mtime, mtime))


def boxes(folder: Path, share: float, rng: np.random.Generator, seed: int) -> float:
    """Two forget boxes per image; the bad class wins in about ``share`` of them.

    One box in 20 has no matched prediction (NaN). Returns the BLP the file gives."""
    n = 2 * N_IMG
    scores = rng.uniform(0.0, 0.2, size=(n, 20)).astype(np.float32)
    true = np.tile(np.arange(10), n // 10 + 1)[:n].astype(np.int64)
    bad = (true + 10).astype(np.int64)
    win = rng.random(n) < share
    scores[np.arange(n), true] = np.where(win, 0.3, 0.7)
    scores[np.arange(n), bad] = np.where(win, 0.7, 0.3)
    scores[::20] = np.nan
    image = np.repeat([f"img{seed}_{i:03d}" for i in range(N_IMG)], 2)
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / "boxes.npz", forget_scores=scores, forget_cls_true=true,
                        forget_cls_bad=bad, forget_image_id=image,
                        forget_box_index=np.tile([0, 1], N_IMG))  # fmt: skip
    hit = ~np.isnan(scores).any(axis=1)
    return float(np.mean(win[hit]))


def evaluation(folder: Path, blp_share: float, test_map: float, rng, seed: int, *,
               record: dict | None = None, mtime: float | None = None) -> dict:  # fmt: skip
    blp = boxes(folder, blp_share, rng, seed)
    metrics = {**(record or {}), "test_map": test_map, "test_map50": test_map + 0.15,
               "val_map": test_map + 0.01, "forget_blp": blp, "forget_missed": 0.05,
               "test_tcr_pair": 0.05, "mem_auc": 0.55, "eval_seconds": 100.0}  # fmt: skip
    _write(folder / "metrics.json", metrics)
    _done(folder, mtime)
    return metrics


def build(root: Path) -> dict:
    """Write the fake tree under ``root``; returns ``EXPECT``."""
    rng = np.random.default_rng(123)
    root = Path(root)
    t, a, k = root / "runs" / "T", root / "checkpoints" / "A", root / "checkpoints" / "K"
    for s in SEEDS:
        flip = _flip(s)
        orig, retrain = f"T-{MODEL}-{flip}-e100", f"T-{MODEL}-retain_r10_s{s}-e100"
        retrain_wall = 7000.0 + 100 * s
        for run_id, wall, kind in ((orig, 7600.0, "original"), (retrain, retrain_wall, "retrain")):
            folder = t / run_id
            _write(folder / "run_log.json", {"run_id": run_id, "wall_s_total": wall,
                                             "energy_kwh_total": wall / 36000})  # fmt: skip
            _write(folder / "metrics.json", {"metrics/mAP50-95(B)": 0.59 + 0.002 * s})
            _done(folder)
            m = evaluation(folder / f"eval-{flip}", BLP[kind] + 0.002 * s, 0.58 + 0.001 * s, rng, s,
                           record={"run_id": run_id, "flip_id": flip})  # fmt: skip
            EXPECT[(kind, s)] = m
        for u in METHODS:
            run_id = f"A-{MODEL}-{flip}-{u}-sel"
            folder = a / run_id
            wall = 0.1 * retrain_wall if u != "ssd" else 0.02 * retrain_wall
            info = {"run_id": run_id, "model": MODEL, "flip_id": flip, "method": u, "seed": s,
                    "wall_s": wall, "energy_kwh": wall / 40000}  # fmt: skip
            _write(folder / "unlearn.json", info)
            m = evaluation(folder, BLP[u] + 0.02 * ((s * 7) % 3), 0.575 + 0.001 * s, rng, s,
                           record={**info, "evaluated": True, "ref": retrain})  # fmt: skip
            EXPECT[(u, s)] = m
        # Fold-AR at strong (p = 0.5) of every model of the unit, no recovery.
        sources = [(f"A-{MODEL}-{flip}-{u}-sel", BLP[u] + BLP["c_unlearned_extra"]) for u in METHODS]
        sources += [(retrain, BLP["c_retrain"]), (orig, BLP["c_original"])]
        for source, share in sources:
            kid = f"K-{source}-fold-ar-p50"
            _write(k / kid / "report.json", {"id": kid, "wall_s": 5.0, "params_before": 3e6,
                                             "params_after": 1.5e6, "removed_share": 0.5})  # fmt: skip
            _done(k / kid)
            EXPECT[("K", kid)] = evaluation(
                k / kid / f"eval-{flip}", share, 0.40, rng, s,
                record={"model": kid, "refs": {"agree_f1_raw": retrain, "agree_f1": kid},
                        "agree_f1": 0.8, "agree_f1_raw": 0.7})  # fmt: skip
        if s < 3:  # H1.3 at p = 0.2: Fold-AR 3 points above BN-scale pruning.
            for variant, test_map in (("fold-ar", 0.55 + 0.001 * s), ("bn_prune-calib", 0.52)):
                kid = f"K-{orig}-{variant}-p20"
                _write(k / kid / "report.json", {"id": kid, "wall_s": 4.0})
                _done(k / kid)
                evaluation(k / kid / f"eval-{flip}", 0.6, test_map, rng, s,
                           record={"model": kid, "refs": {"agree_f1_raw": retrain}})  # fmt: skip
    # Duplicate: an older copy of one A run (another folder name, same recorded run ID).
    dup_id = f"A-{MODEL}-{_flip(0)}-ft-sel"
    old = a / f"{dup_id}.old"
    _write(old / "unlearn.json", {"run_id": dup_id, "wall_s": 1.0, "energy_kwh": 0.0})
    evaluation(old, 0.95, 0.10, rng, 0, record={"run_id": dup_id, "evaluated": True, "flip_id": _flip(0)},
               mtime=1_000_000.0)  # fmt: skip
    # A folder that is not a model ID, and an unfinished run.
    _done(a / "tune-yolov8n-confusion_r10_s0-ft-c0")
    _done(a / "A-yolov8n-not-a-run")
    (t / f"T-yolo11n-{_flip(0)}-e100").mkdir(parents=True, exist_ok=True)
    # Block L: the unmerged architecture.
    arch = f"T-{MODEL}-{_flip(0)}-e100"
    _write(root / "checkpoints" / "L" / arch / "metrics.json",
           {"arch": arch, "params": 3.0e6, "gflops": 8.7, "onnx_mb": 12.0, "lat_gpu_ms": 3.0,
            "lat_cpu_ms": 40.0})  # fmt: skip
    _done(root / "checkpoints" / "L" / arch)
    # Projection report of seed 0.
    proj = root / "checkpoints" / "D" / "projection"
    proj.mkdir(parents=True, exist_ok=True)
    lines = ["unit,method,p,gid,region,producer,n,k,delta_norm2,removed_share,ari"]
    for u in METHODS:
        lines.append(f"{MODEL}-{_flip(0)},{u},0.5,g1,backbone,c1,16,8,1.0,0.2,0.9")
        lines.append(f"{MODEL}-{_flip(0)},{u},0.5,g2,neck,c2,16,8,3.0,0.6,0.5")
    (proj / f"{MODEL}-{_flip(0)}.csv").write_text("\n".join(lines) + "\n")
    (proj / f"{MODEL}-{_flip(0)}.DONE").write_text("ok\n")
    EXPECT["removed_share"] = (1.0 * 0.2 + 3.0 * 0.6) / 4.0
    EXPECT["mean_ari"] = 0.7
    EXPECT["dup_id"] = dup_id
    return EXPECT
