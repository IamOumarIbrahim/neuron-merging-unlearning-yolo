"""Job generators of the experiment blocks (block A: spec Sections 9.3, 11 and 13).

Block A reads ``configs/experiments/A.yaml`` and builds 286 jobs:

==============  =====  ==========================================================
group           count  job ID and what it runs
==============  =====  ==========================================================
eval-orig       40     ``A-<m>-<flip>-eval-orig``: evaluate the original model
eval-retrain    40     ``A-<m>-<flip>-eval-retrain``: evaluate the retraining model
eval-clean      6      ``A-<m>-clean_s<seed>-eval``: evaluate the clean model
tune            16     ``A-<m>-<type>-tune-<method>``: tune on ``<type>_r10_s0``
run             160    ``A-<m>-<flip>-<method>-sel``: unlearn with the tuned setting
ablation        24     ``A-<m>-confusion_r10_s<seed>-ft-ep<E>``: FT with E epochs
==============  =====  ==========================================================

Every command names models by training run ID (``T-<m>-<view>-e<epochs>``) and
holds no path: the running queue runner fills in only ``{views_dir}``. The
dependencies use the block T job IDs, which equal the training run IDs. Each
unlearning run depends on the tuning job of its model, flip type and method, so
it never starts before the tuned setting it reads exists.

This module imports only ``nmu.queue.store``, so ``nmu.queue.blocks`` can
register ``block_A`` without a circular import.
"""

from __future__ import annotations

import json
import re

from nmu.queue.store import Job

PY = ["pixi", "run", "python"]
GROUPS = ("eval-orig", "eval-retrain", "eval-clean", "tune", "run", "ablation")
_GROUP_RES = (
    ("eval-orig", re.compile(r"A-[A-Za-z0-9]+-.+-eval-orig")),
    ("eval-retrain", re.compile(r"A-[A-Za-z0-9]+-.+-eval-retrain")),
    ("eval-clean", re.compile(r"A-[A-Za-z0-9]+-clean_s\d+-eval")),
    ("tune", re.compile(r"A-[A-Za-z0-9]+-[a-z]+-tune-[a-z_]+")),
    ("run", re.compile(r"A-[A-Za-z0-9]+-.+-[a-z_]+-sel")),
    ("ablation", re.compile(r"A-[A-Za-z0-9]+-.+-ft-ep\d+")),
)
_FLIP = re.compile(r"([a-z]+)_r(\d{2})_s(\d+)")


def group_of(job_id: str) -> str:
    """The group of a block A job ID (see the module docstring)."""
    for name, pattern in _GROUP_RES:
        if pattern.fullmatch(job_id):
            return name
    raise ValueError(f"{job_id!r} is not a block A job ID.")


def _parse_flip(flip: str) -> tuple[str, int, int]:
    """``confusion_r10_s3`` -> ("confusion", 10, 3). Kept local: no import of nmu.flips."""
    m = _FLIP.fullmatch(flip)
    if not m:
        raise ValueError(f"{flip!r} is not a flip-set ID such as confusion_r10_s0.")
    return m[1], int(m[2]), int(m[3])


def flip_ids(cfg: dict) -> list[str]:
    """The flip sets of block A, in the order of the YAML file (type, rate, seed, extras)."""
    ids = [
        f"{t}_r{int(r):02d}_s{int(s)}"
        for t in cfg["flip_types"]
        for r in cfg["rates"]
        for s in cfg["seeds"]
    ]
    ids += list(cfg.get("extra_flip_ids", []))
    for flip in ids:
        _parse_flip(flip)
    return ids


def block_A(cfg: dict) -> list[Job]:
    """The 286 jobs of block A (see the module docstring), evaluations first."""
    block, epochs = cfg["block"], int(cfg["train_epochs"])
    est, prio, parts = cfg["est_hours"], cfg["priority"], cfg["eval_parts"]
    methods, flips = list(cfg["methods"]), flip_ids(cfg)

    def train(m: str, view: str) -> str:  # block T run ID = block T job ID
        return f"T-{m}-{view}-e{epochs}"

    def retain(m: str, flip: str) -> str:
        _, rate, seed = _parse_flip(flip)
        return train(m, f"retain_r{rate:02d}_s{seed}")

    def tune_id(m: str, flip_type: str, method: str) -> str:
        return f"{block}-{m}-{flip_type}-tune-{method}"

    def job(job_id, script, args, deps, hours, priority) -> Job:
        cmd = [*PY, f"scripts/{script}", *[str(a) for a in args]]
        return Job(id=job_id, block=block, cmd=cmd, deps=list(dict.fromkeys(deps)),
                   est_hours=float(hours), priority=int(priority))  # fmt: skip

    def unlearn(m, flip, method, run_id, extra, hours, priority) -> Job:
        flip_type, _, seed = _parse_flip(flip)
        orig, ref = train(m, flip), retain(m, flip)
        args = ["--model", orig, "--flip-id", flip, "--method", method, "--selected", *extra,
                "--seed", seed, "--run-id", run_id, "--ref", ref]  # fmt: skip
        deps = [tune_id(m, flip_type, method), orig, ref]
        return job(run_id, "unlearn.py", args, deps, hours, priority)

    jobs: list[Job] = []
    # Evaluation of every block T model that block A reads.
    for m in cfg["models"]:
        for flip in flips:
            orig, ref = train(m, flip), retain(m, flip)
            args = ["--run-id", orig, "--flip-id", flip, "--ref-run", ref,
                    "--parts", ",".join(parts["original"])]  # fmt: skip
            jobs.append(job(f"{block}-{m}-{flip}-eval-orig", "pipeline_eval.py", args,
                            [orig, ref], est["eval"], prio["eval"]))  # fmt: skip
        for flip in flips:  # one per flip set: the bad labels differ by type
            ref = retain(m, flip)
            args = ["--run-id", ref, "--flip-id", flip, "--parts", ",".join(parts["retrain"])]
            jobs.append(job(f"{block}-{m}-{flip}-eval-retrain", "pipeline_eval.py", args,
                            [ref], est["eval"], prio["eval"]))  # fmt: skip
        for seed in cfg["clean_seeds"]:
            run = train(m, f"clean_s{int(seed)}")
            args = ["--run-id", run, "--parts", ",".join(parts["clean"])]
            jobs.append(job(f"{block}-{m}-clean_s{int(seed)}-eval", "pipeline_eval.py", args,
                            [run], est["eval"], prio["eval"]))  # fmt: skip
    # Tuning: once per model, flip type and method, on <type>_<tune_flip>.
    for m in cfg["models"]:
        for flip_type in cfg["flip_types"]:
            flip = f"{flip_type}_{cfg['tune_flip']}"
            for method in methods:
                args = ["--model", train(m, flip), "--flip-id", flip, "--method", method]
                jobs.append(job(tune_id(m, flip_type, method), "unlearn_tune.py", args,
                                [train(m, flip), retain(m, flip)], est["tune"],
                                prio["tune"]))  # fmt: skip
    # Unlearning runs with the tuned setting. The run seed is the flip set's seed.
    for m in cfg["models"]:
        for flip in flips:
            priority = prio["run_headline"] if flip == cfg["headline"] else prio["run"]
            for method in methods:
                jobs.append(unlearn(m, flip, method, f"{block}-{m}-{flip}-{method}-sel", [],
                                    est["run"], priority))  # fmt: skip
    # FT budget ablation (spec Section 13): the tuned FT setting with other epochs.
    abl = cfg["ablation"]
    for m in cfg["models"]:
        for seed in abl["seeds"]:
            flip = f"{abl['flip_type']}_r{int(abl['rate']):02d}_s{int(seed)}"
            for ep in abl["epochs"]:
                extra = ["--hparams", json.dumps({"epochs": int(ep)})]  # one item: no shell
                run_id = f"{block}-{m}-{flip}-ft-ep{int(ep)}"
                jobs.append(unlearn(m, flip, "ft", run_id, extra, est["ablation"],
                                    prio["ablation"]))  # fmt: skip

    ids = [j.id for j in jobs]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise ValueError(f"Block {block} lists the same job twice: {duplicates}")
    for j in jobs:
        group_of(j.id)  # every ID belongs to exactly one known group
    return jobs


def __getattr__(name: str):
    """``block_B``, ``block_C``, ``block_D`` and ``block_L`` live in ``nmu.pipelines.bcdl``."""
    if name in ("block_B", "block_C", "block_D", "block_L"):
        from nmu.pipelines import bcdl

        return getattr(bcdl, name)
    raise AttributeError(name)
