"""Unlearn one original model, save it and evaluate it (spec Section 9.3, block A).

Usage:
  pixi run python scripts/unlearn.py --model T-yolov8n-confusion_r10_s0-e100 \
      --flip-id confusion_r10_s0 --method scrub --selected --seed 0 \
      --run-id A-yolov8n-confusion_r10_s0-scrub-sel [--ref T-yolov8n-retain_r10_s0-e100]

Settings (at least one):
  --grid-index K   setting cK of the method's grid (K = 0 to 3)
  --selected       the setting chosen by scripts/unlearn_tune.py,
                   from configs/unlearn/<model>-<flip_type>.yaml
  --hparams JSON   explicit settings, for example '{"epochs": 1, "lr0": 0.001}' for ft.
                   With --grid-index or --selected, its keys replace those values:
                   --method ft --selected --hparams '{"epochs": 1}' keeps the tuned lr0.
--grid-index and --selected exclude each other.

--model and --ref take a model file or a finished training run ID
(T-<model>-<view>-e<epochs> means runs/T/<run id>/weights/last.pt under the data root).

Output folder: checkpoints/A/<run id>/ under the data root, with model.pt (FP32),
run_log.json, unlearn.json, metrics.json, test_stats.npz, boxes.npz and DONE.
Evaluation parts: test, forget, control, plus agreement with --ref. --no-eval skips it.
A finished run exits at once with code 0 (the queue may run a job twice).

Methods: ft, neggrad_plus, scrub, ssd.
"""

import argparse
import json
import sys
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--model", required=True, help="original model: .pt file or training run ID")
    p.add_argument("--flip-id", required=True, help="flip set, for example confusion_r10_s0")
    p.add_argument("--method", required=True, choices=["ft", "neggrad_plus", "scrub", "ssd"])
    which = p.add_mutually_exclusive_group()
    which.add_argument("--grid-index", type=int, default=None, help="grid setting c0 to c3")
    which.add_argument("--selected", action="store_true", help="the tuned setting")
    p.add_argument("--hparams", default=None, help="JSON settings (alone or replacing values)")
    p.add_argument("--seed", type=int, required=True, help="run seed (batch order, augmentation)")
    p.add_argument("--run-id", required=True, help="output folder name under checkpoints/A")
    p.add_argument("--ref", default=None, help="reference (retraining) model: file or run ID")
    p.add_argument("--no-eval", action="store_true", help="unlearn and save only")
    p.add_argument("--model-name", default=None, help="yolov8n, yolo11n, ... (default: from "
                   "the run ID or the checkpoint)")  # fmt: skip
    p.add_argument("--config-dir", type=Path, default=None, help="default: configs/unlearn")
    p.add_argument("--out-root", type=Path, default=None, help="default: checkpoints/A")
    p.add_argument("--batch", type=int, default=16, help="training batch (default 16)")
    p.add_argument("--workers", type=int, default=None, help="loader workers (default: recipe)")
    p.add_argument("--eval-batch", type=int, default=32, help="evaluation batch (default 32)")
    p.add_argument("--data", default=None, help="test hook: JSON with retain_view, forget_view, "
                   "train_view, imgsz instead of the flip set's views")  # fmt: skip
    p.add_argument("--limit", type=int, default=None, help="test hook: first N images of every "
                   "evaluation view (never for results)")  # fmt: skip
    return p


def main(argv: list[str]) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.grid_index is None and not args.selected and args.hparams is None:
        parser.error("choose the settings: --grid-index, --selected or --hparams")

    from nmu.unlearn import jobs
    from nmu.unlearn.loaders import UnlearnData

    override = json.loads(args.hparams) if args.hparams else None
    data = UnlearnData(**json.loads(args.data)) if args.data else None
    metrics, already = jobs.unlearn_job(
        model=args.model, flip_id=args.flip_id, method=args.method, seed=args.seed,
        run_id=args.run_id, grid_index=args.grid_index, selected=args.selected,
        override=override, ref=args.ref, evaluate=not args.no_eval, model_name=args.model_name,
        config_dir=args.config_dir, out_root=args.out_root, data=data, batch=args.batch,
        workers=args.workers, eval_batch=args.eval_batch, limit=args.limit,
    )  # fmt: skip
    if already:
        print(f"{args.run_id}: already done.")
        return 0
    import nmu.eval as ne

    print(ne.format_table({k: v for k, v in metrics.items()
                           if isinstance(v, (int, float)) and not isinstance(v, bool)}))  # fmt: skip
    print(f"{args.run_id}: done ({metrics['method']}, {metrics['setting']}, "
          f"{metrics['wall_s']:.1f} s).")  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
