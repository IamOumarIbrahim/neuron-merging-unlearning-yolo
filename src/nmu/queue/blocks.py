"""Experiment blocks: turn a block YAML file into queue jobs."""

from __future__ import annotations

import re
from pathlib import Path

import yaml

from .store import Job

VIEWS_PLACEHOLDER = "{views_dir}"  # replaced by the runner just before the job starts


def _train_job(
    block: str, model: str, run_view: str, data_view: str, seed: int, epochs: int,
    est_hours: float, priority: int,
) -> Job:  # fmt: skip
    run_id = f"{block}-{model}-{run_view}-e{epochs}"
    cmd = [
        "pixi", "run", "python", "scripts/train.py",
        "--run-id", run_id,
        "--model", model,
        "--data", f"{VIEWS_PLACEHOLDER}/{data_view}.yaml",
        "--seed", str(seed),
        "--epochs", str(epochs),
        "--block", block,
    ]  # fmt: skip
    return Job(id=run_id, block=block, cmd=cmd, est_hours=est_hours, priority=priority)


def _seed_of(view: str) -> int:
    match = re.search(r"_s(\d+)$", view)
    if not match:
        raise ValueError(f"View name {view!r} does not end in _s<seed>.")
    return int(match.group(1))


def block_T(cfg: dict) -> list[Job]:
    """The training jobs of block T, in the order the groups are listed (headline first)."""
    block, epochs, est = cfg["block"], int(cfg["epochs"]), float(cfg["est_hours"])
    jobs: list[Job] = []
    for group in cfg["views"]:
        priority = int(group["priority"])
        for view in group["names"]:
            for model in cfg["models"]:
                seed = _seed_of(view)
                jobs.append(_train_job(block, model, view, view, seed, epochs, est, priority))
    clean = cfg["clean"]
    priority = int(clean["priority"])
    for seed in clean["seeds"]:
        for model in cfg["models"]:
            run_view = f"clean_s{seed}"
            jobs.append(
                _train_job(block, model, run_view, clean["view"], int(seed), epochs, est, priority)
            )
    ids = [j.id for j in jobs]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise ValueError(f"Block {block} lists the same run twice: {duplicates}")
    return jobs


def block_A(cfg: dict) -> list[Job]:
    """Block A lives in ``nmu.pipelines.blocks``. Imported here on use: no circular import."""
    from nmu.pipelines.blocks import block_A as build

    return build(cfg)


def _bcdl(name: str):
    """Blocks B, C, D and L live in ``nmu.pipelines.bcdl``, imported on use."""

    def build(cfg: dict) -> list[Job]:
        from nmu.pipelines import bcdl

        return getattr(bcdl, f"block_{name}")(cfg)

    build.__name__ = f"block_{name}"
    return build


block_B, block_C, block_D, block_L = (_bcdl(n) for n in "BCDL")

BLOCKS = {"T": block_T, "A": block_A, "B": block_B, "C": block_C, "D": block_D, "L": block_L}


def group_of(block: str, job_id: str) -> str:
    """A short group name of a job, for ``jobqueue.py add --dry-run``."""
    if block == "A":
        from nmu.pipelines.blocks import group_of as group_A

        return group_A(job_id)
    if block == "T":
        view = re.fullmatch(r"T-[A-Za-z0-9]+-(.+)-e\d+", job_id)
        kind = view[1].split("_")[0] if view else "other"
        return {"clean": "clean", "retain": "retrain"}.get(kind, "original")
    if block in ("B", "C", "D", "L"):
        from nmu.pipelines.bcdl import group_of as group_bcdl

        return group_bcdl(block, job_id)
    return block


def load_block(path: Path) -> list[Job]:
    """Read a block YAML file and build its jobs."""
    cfg = yaml.safe_load(Path(path).read_text())
    name = cfg.get("block")
    if name not in BLOCKS:
        raise ValueError(f"Unknown block {name!r} in {path}. Known blocks: {sorted(BLOCKS)}.")
    return BLOCKS[name](cfg)
