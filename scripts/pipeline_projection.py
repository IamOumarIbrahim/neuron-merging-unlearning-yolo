"""Projection report of one block D unit (spec Section 9.8, H3.3), on the CPU.

Usage:
  pixi run python scripts/pipeline_projection.py --unit yolov8n-confusion_r10_s0 \
      --ratios 0.1,0.2,0.3,0.5,0.7 --repair ar [--methods ft,neggrad_plus,scrub,ssd]

projection_report(original, unlearned, p, seed, repair) for every unlearned model of the
unit (block A) and every ratio, in ckpt_dir()/D/projection/<unit>.csv (the M06b columns
plus unit, method and p). <unit>.DONE is written last. A finished unit exits at once.

Exit codes: 0 done or already done, 1 bad input or a missing model.
"""

import argparse
import sys

from nmu.pipelines import steps


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--unit", required=True, help="<model>-<flip id>")
    p.add_argument("--ratios", default="0.1,0.2,0.3,0.5,0.7")
    p.add_argument("--repair", default="ar")
    p.add_argument("--methods", default="ft,neggrad_plus,scrub,ssd")
    p.add_argument("--epochs", type=int, default=100, help="block T epochs (run IDs end in -e100)")
    return p


def main(argv: list[str]) -> int:
    args = build_parser().parse_args(argv)

    def body() -> int:
        out = steps.projection(
            args.unit, points=[float(x) for x in args.ratios.split(",")], repair=args.repair,
            methods=args.methods.split(","), epochs=args.epochs,
        )  # fmt: skip
        print(f"{args.unit}: {out.name} done")
        return 0

    return steps.run_main(body)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
