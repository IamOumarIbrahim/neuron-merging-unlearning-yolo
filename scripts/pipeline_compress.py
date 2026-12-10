"""Compress one source model at a list of points, recover and evaluate (blocks B and D).

Usage:
  pixi run python scripts/pipeline_compress.py --source T-yolov8n-confusion_r10_s0-e100 \
      --flip-id confusion_r10_s0 --method fold --repair ar --points 0.1,0.2,0.3,0.5,0.7 \
      --full-at all --ref T-yolov8n-retain_r10_s0-e100 [--cref T-yolov8n-retain_r10_s0-e100] \
      [--keep ms] [--settings G1:2,G2:5,neck] [--other-parts forget] [--recover-view VIEW]

Models are IDs (T-, A-, K-), never paths. Points are ratios or mild and strong (read
from configs/experiments/ratios.yaml). Each point is ckpt_dir()/K/<K id>/ with DONE
written last, and its evaluation eval-<flip id>/. A rerun skips finished points.
--full-at: points with the full evaluation (test, forget, control, agreement): all, ms
(mild and strong only) or none. Other points get --other-parts. --ref is the plain
retraining model (agree_f1_raw), --cref the retraining model whose compressed copy at
the same setting is the second reference at mild and strong (agree_f1). --keep ms saves
model.pt at mild and strong. --recover-view adds the recovery fine-tune on that view.

Exit codes: 0 done or already done, 1 bad input or a missing model.
"""

import argparse
import sys

from nmu.pipelines import steps


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--source", required=True, help="source model ID")
    p.add_argument("--flip-id", required=True, help="flip set: seed, calibration, evaluation")
    p.add_argument("--method", required=True)
    p.add_argument("--repair", required=True)
    p.add_argument("--points", default=None, help="ratios or mild,strong (not for int8, int4)")
    p.add_argument("--settings", default=None, help="designs G1:g, G2:g and regions")
    p.add_argument("--full-at", default="all", choices=("all", "ms", "none"))
    p.add_argument("--other-parts", default=None, help="parts of the other points")
    p.add_argument("--ref", default=None, help="plain retraining model ID")
    p.add_argument("--cref", default=None, help="retraining model ID for the compressed reference")
    p.add_argument("--keep", default="none", choices=("none", "ms"))
    p.add_argument("--recover-view", default=None, help="recovery fine-tune on this view")
    steps.add_hook_args(p)
    return p


def main(argv: list[str]) -> int:
    args = build_parser().parse_args(argv)

    def body() -> int:
        hooks = steps.hooks_from(args)
        out = steps.sweep(
            args.source, args.flip_id, args.method, args.repair,
            points=args.points.split(",") if args.points else None,
            settings=args.settings.split(",") if args.settings else None,
            full_at=args.full_at,
            other_parts=args.other_parts.split(",") if args.other_parts else None,
            ref=args.ref, cref=args.cref, keep=args.keep, recover_view=args.recover_view,
            hooks=hooks,
        )  # fmt: skip
        for point in out:
            print(f"{point['id']}: done")
        return 0

    return steps.run_main(body)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
