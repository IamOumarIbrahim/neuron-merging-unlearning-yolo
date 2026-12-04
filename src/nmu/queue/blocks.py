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
        for view in group["names"]:
            for model in cfg["models"]:
                jobs.append(
                    _train_job(
                        block,
                        model,
                        view,
                        view,
                        _seed_of(view),
                        epochs,
                        est,
                        int(group["priority"]),
                    )  # fmt: skip
                )
    clean = cfg["clean"]
    for seed in clean["seeds"]:
        for model in cfg["models"]:
            jobs.append(
                _train_job(
                    block,
                    model,
                    f"clean_s{seed}",
                    clean["view"],
                    int(seed),
                    epochs,
                    est,
                    int(clean["priority"]),
                )  # fmt: skip
            )
    ids = [j.id for j in jobs]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise ValueError(f"Block {block} lists the same run twice: {duplicates}")
    return jobs


BLOCKS = {"T": block_T}


def load_block(path: Path) -> list[Job]:
    """Read a block YAML file and build its jobs."""
    cfg = yaml.safe_load(Path(path).read_text())
    name = cfg.get("block")
    if name not in BLOCKS:
        raise ValueError(f"Unknown block {name!r} in {path}. Known blocks: {sorted(BLOCKS)}.")
    return BLOCKS[name](cfg)
