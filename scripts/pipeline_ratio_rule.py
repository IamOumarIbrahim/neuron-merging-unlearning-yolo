"""Decide the mild and strong merge ratios of one model (spec Section 9.7, block B).

Usage:
  pixi run python scripts/pipeline_ratio_rule.py --model yolov8n --flip-id confusion_r10_s0 \
      --variant fold-ar --ratios 0.1,0.2,0.3,0.5,0.7 --mild-drop 1.0 --strong-drop 5.0

For each ratio, the retraining model of the flip set is compressed, recovered on its
retain view (5 epochs) and scored on validation. Mild is the largest ratio with a drop of
at most --mild-drop points of validation mAP50-95 from the retraining model, strong the
same with --strong-drop. If none qualifies: 0.1. The entry of the model in
configs/experiments/ratios.yaml is written last. A finished entry exits at once.

Exit codes: 0 done or already done, 1 bad input, a missing model or another rule.
"""

import argparse
import sys

from nmu.pipelines import steps


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--model", required=True, help="yolov8n or yolo11n")
    p.add_argument("--flip-id", default="confusion_r10_s0")
    p.add_argument("--variant", default="fold-ar")
    p.add_argument("--ratios", default="0.1,0.2,0.3,0.5,0.7")
    p.add_argument("--mild-drop", type=float, default=1.0)
    p.add_argument("--strong-drop", type=float, default=5.0)
    p.add_argument("--epochs", type=int, default=100, help="block T epochs (run IDs end in -e100)")
    steps.add_hook_args(p)
    return p


def main(argv: list[str]) -> int:
    args = build_parser().parse_args(argv)

    def body() -> int:
        out = steps.ratio_rule(
            args.model, flip=args.flip_id, variant=args.variant,
            points=[float(x) for x in args.ratios.split(",")], mild_drop=args.mild_drop,
            strong_drop=args.strong_drop, epochs=args.epochs, hooks=steps.hooks_from(args),
        )  # fmt: skip
        print(f"{args.model}: mild {out['mild']:g}, strong {out['strong']:g}")
        return 0

    return steps.run_main(body)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
