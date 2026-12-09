"""Evaluate one finished block T model for block A, by run ID (spec Section 11).

Usage:
  pixi run python scripts/pipeline_eval.py --run-id T-yolov8n-confusion_r10_s0-e100 \
      --flip-id confusion_r10_s0 --ref-run T-yolov8n-retain_r10_s0-e100 \
      --parts test,forget,control,agreement
  pixi run python scripts/pipeline_eval.py --run-id T-yolov8n-retain_r10_s0-e100 \
      --flip-id uniform_r10_s0 --parts test,forget,control
  pixi run python scripts/pipeline_eval.py --run-id T-yolov8n-clean_s0-e100 --parts test

The model is runs/T/<run id>/weights/last.pt under the data root (found with nmu.paths,
never from a path in the command). The run must be finished (DONE). The reference
model (--ref-run, needed for the agreement part) is another finished run ID.

Output folder: runs/T/<run id>/eval-<flip id>/ (eval-clean/ without --flip-id), with
metrics.json, test_stats.npz, boxes.npz, and DONE written last. A folder with DONE and
the same settings exits at once with code 0 (the queue may run a job twice). A folder
without DONE (a job killed halfway) is evaluated again. A folder with DONE but other
settings is an error, never a silent reuse.

Exit codes: 0 done or already done, 1 bad input or settings mismatch.
"""

import argparse
import json
import re
import sys
from pathlib import Path

TRAIN_RUN = re.compile(r"T-[A-Za-z0-9]+-[A-Za-z0-9_]+-e[0-9]+")
STALE = ("DONE", "metrics.json", "metrics.json.tmp", "test_stats.npz", "boxes.npz")
RECORD_KEYS = ("run_id", "flip_id", "ref_run", "parts", "eval_limit")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--run-id", required=True, help="training run ID, T-<model>-<view>-e<epochs>")
    p.add_argument("--flip-id", default=None, help="flip set for the forget and control parts")
    p.add_argument("--ref-run", default=None, help="reference (retraining) run ID, for agreement")
    p.add_argument("--parts", default="test", help="evaluation parts (default test)")
    p.add_argument("--batch", type=int, default=32, help="GPU batch size (default 32)")
    p.add_argument("--limit", type=int, default=None, help="test hook: first N images of every "
                   "view (never for results)")  # fmt: skip
    p.add_argument("--runs-root", type=Path, default=None, help="test hook: folder holding "
                   "T/<run id>/ (default: runs/ under the data root)")  # fmt: skip
    return p


def runs_root_of(runs_root: Path | None) -> Path:
    from nmu import paths

    return Path(runs_root) if runs_root is not None else paths.runs_dir()


def eval_folder(run_id: str, flip_id: str | None, runs_root: Path | None = None) -> Path:
    return runs_root_of(runs_root) / "T" / run_id / f"eval-{flip_id or 'clean'}"


def resolve_run(run_id: str, runs_root: Path | None) -> Path:
    """A finished training run ID -> its weights/last.pt."""
    if not TRAIN_RUN.fullmatch(run_id):
        raise ValueError(f"{run_id!r} is not a training run ID such as "
                         "T-yolov8n-confusion_r10_s0-e100.")  # fmt: skip
    folder = runs_root_of(runs_root) / "T" / run_id
    if not folder.is_dir():
        raise FileNotFoundError(f"No training run {run_id} in the runs folder.")
    if not (folder / "DONE").is_file():
        raise RuntimeError(f"Training run {run_id} is not finished (no DONE file).")
    last = folder / "weights" / "last.pt"
    if not last.is_file():
        raise FileNotFoundError(f"Training run {run_id} has no weights/last.pt.")
    return last


def check(args) -> tuple[Path, Path | None, tuple[str, ...]]:
    """Check the input. Returns (model file, reference file or None, parts)."""
    import nmu.eval as ne
    from nmu import flips

    parts = ne.parse_parts(args.parts)
    if args.flip_id is not None:
        flips.parse_flip_id(args.flip_id)
    elif {"forget", "control"} & set(parts):
        raise ValueError("The parts forget and control need --flip-id.")
    if "agreement" in parts and args.ref_run is None:
        raise ValueError("The part agreement needs --ref-run.")
    model = resolve_run(args.run_id, args.runs_root)
    ref = resolve_run(args.ref_run, args.runs_root) if args.ref_run is not None else None
    return model, ref, parts


def is_done(folder: Path, record: dict) -> bool:
    """True when DONE and metrics.json exist with the same settings. Other settings: error."""
    if not ((folder / "DONE").is_file() and (folder / "metrics.json").is_file()):
        return False
    old = json.loads((folder / "metrics.json").read_text())
    old = {k: old.get(k) for k in RECORD_KEYS}
    if old != record:
        raise ValueError(
            f"{folder} already holds an evaluation with other settings ({old}). "
            "Delete the folder to evaluate again."
        )
    return True


def main(argv: list[str]) -> int:
    args = build_parser().parse_args(argv)
    record = {
        "run_id": args.run_id, "flip_id": args.flip_id, "ref_run": args.ref_run,
        "parts": None, "eval_limit": args.limit,
    }  # fmt: skip
    try:
        model, ref, parts = check(args)
        record["parts"] = list(parts)
        folder = eval_folder(args.run_id, args.flip_id, args.runs_root)
        if is_done(folder, record):
            print(f"{args.run_id} eval-{args.flip_id or 'clean'}: already done.")
            return 0
    except (ValueError, FileNotFoundError, RuntimeError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 1

    import nmu.eval as ne

    folder.mkdir(parents=True, exist_ok=True)
    for name in STALE:  # a job killed halfway: start the folder again
        (folder / name).unlink(missing_ok=True)
    metrics = ne.evaluate(
        model, args.flip_id, ref, parts, out_dir=folder, batch=args.batch, limit=args.limit
    )
    ne.save_metrics({**record, **metrics}, folder / "metrics.json")
    (folder / "DONE").write_text("ok\n")
    print(ne.format_table({k: v for k, v in metrics.items()
                           if isinstance(v, (int, float)) and not isinstance(v, bool)}))  # fmt: skip
    print(f"{args.run_id} eval-{args.flip_id or 'clean'}: done.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
