"""Tune one unlearning method for one model and flip type (spec Section 9.3).

Usage:
  pixi run python scripts/unlearn_tune.py --model T-yolov8n-confusion_r10_s0-e100 \
      --flip-id confusion_r10_s0 --method scrub

Runs the four grid settings c0 to c3 on the original model (seed 0 unless --seed),
measures the validation mAP50-95 and the mean bad-class score on the forget boxes,
and chooses: among the settings at most 1.0 point below the original model's
validation mAP50-95, the lowest bad score; if none qualifies, the best validation
mAP50-95. Writes the method's section of configs/unlearn/<model>-<flip_type>.yaml.
Each setting's model and numbers are kept under checkpoints/A/tune-... (data root),
so a stopped job resumes. A method already tuned on this flip set exits at once.

--model takes a model file or a finished training run ID (T-<model>-<view>-e<epochs>).
"""

import argparse
import json
import sys
from pathlib import Path


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--model", required=True, help="original model: .pt file or training run ID")
    p.add_argument("--flip-id", required=True, help="flip set, for example confusion_r10_s0")
    p.add_argument("--method", required=True, choices=["ft", "neggrad_plus", "scrub", "ssd"])
    p.add_argument("--seed", type=int, default=0, help="run seed (default 0)")
    p.add_argument("--model-name", default=None, help="yolov8n, yolo11n, ... (default: from "
                   "the run ID or the checkpoint)")  # fmt: skip
    p.add_argument("--config-dir", type=Path, default=None, help="default: configs/unlearn")
    p.add_argument("--work-root", type=Path, default=None, help="default: checkpoints/A")
    p.add_argument("--val-view", default="val", help="validation view (default val)")
    p.add_argument("--batch", type=int, default=16, help="training batch (default 16)")
    p.add_argument("--workers", type=int, default=None, help="loader workers (default: recipe)")
    p.add_argument("--eval-batch", type=int, default=32, help="evaluation batch (default 32)")
    p.add_argument("--hparams", default=None, help="test hook: JSON values that replace grid "
                   "values in every setting")  # fmt: skip
    p.add_argument("--data", default=None, help="test hook: JSON with retain_view, forget_view, "
                   "train_view, imgsz instead of the flip set's views")  # fmt: skip
    args = p.parse_args(argv)

    from nmu import flips
    from nmu.eval import run as er
    from nmu.unlearn import jobs, tune
    from nmu.unlearn.loaders import UnlearnData

    path, name_from_id = jobs.resolve_model(args.model)
    name = args.model_name or name_from_id or jobs.model_name_of(er.as_module(path))
    section = tune.tune(
        path, args.method, args.flip_id, model_name=name, seed=args.seed,
        config_dir=args.config_dir, work_root=args.work_root,
        data=UnlearnData(**json.loads(args.data)) if args.data else None,
        val_view=args.val_view, overrides=json.loads(args.hparams) if args.hparams else None,
        batch=args.batch, workers=args.workers, eval_batch=args.eval_batch,
    )  # fmt: skip
    flip_type = flips.parse_flip_id(args.flip_id)[0]
    print(f"original val mAP50-95 {section['original_val_map']:.4f}")
    for r in section["rows"]:
        mark = "*" if r["setting"] == section["selected"] else " "
        print(f"{mark} {r['setting']}  val {r['val_map']:.4f}  bad {r['bad_score']:.4f}  "
              f"{r['wall_s']:8.1f} s  {r['hparams']}")  # fmt: skip
    print(f"{args.method}: chose {section['selected']} ({section['rule']}). "
          f"Written to {tune.config_path(name, flip_type, args.config_dir).name}.")  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
