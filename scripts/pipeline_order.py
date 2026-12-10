"""Run one block C order pipeline (spec Section 9.7).

Usage:
  pixi run python scripts/pipeline_order.py --unit yolov8n-confusion_r10_s0 --pipeline UM \
      --method fold --repair ar --ratio mild [--recover] [--unlearn ssd]

Pipelines: RM (retraining -> compress), OM (original -> compress), UM (block A unlearned
model -> compress), MU (the compressed original of OM -> unlearn with the tuned setting).
--recover adds the 5-epoch recovery fine-tune on the retain view after compressing.
--ratio is mild, strong (from configs/experiments/ratios.yaml) or a number. Every model
is saved. Evaluation: test, forget, control, agreement with the plain retraining model
(agree_f1_raw) and the RM model of the same setting (agree_f1).

Exit codes: 0 done or already done, 1 bad input or a missing model.
"""

import argparse
import sys

from nmu.pipelines import steps


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--unit", required=True, help="<model>-<flip id>")
    p.add_argument("--pipeline", required=True, choices=("RM", "UM", "MU", "OM"))
    p.add_argument("--method", required=True, help="compression method")
    p.add_argument("--repair", default="ar")
    p.add_argument("--ratio", required=True, help="mild, strong or a number")
    p.add_argument("--recover", action="store_true", help="recovery fine-tune (retain view)")
    p.add_argument("--unlearn", default=None, help="unlearning method (UM and MU)")
    steps.add_hook_args(p)
    return p


def main(argv: list[str]) -> int:
    args = build_parser().parse_args(argv)

    def body() -> int:
        out = steps.order_pipeline(
            args.unit, args.pipeline, args.method, args.ratio, args.recover,
            repair=args.repair, unlearn=args.unlearn, hooks=steps.hooks_from(args),
        )  # fmt: skip
        print(f"{out['id']}: done")
        return 0

    return steps.run_main(body)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
