"""Evaluate one model and write its metrics as JSON (spec Section 11).

Usage:
  pixi run python scripts/evaluate.py --model <model .pt> --flip-id confusion_r10_s0 \
      [--ref <retraining .pt>] [--parts test,forget,control,agreement] --out <metrics.json>

Parts: test, val, forget, control, agreement, efficiency, latency.
Default: test,forget,control,agreement. "test" also gives val_map and val_map50.
Next to the JSON file, test_stats.npz and boxes.npz are written (for the statistics).
--limit N keeps only the first N images of every view: for quick checks, never for results.
"""

import argparse
import sys
from pathlib import Path


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--model", required=True, type=Path, help="model checkpoint (.pt)")
    parser.add_argument("--flip-id", default=None, help="flip set, for example uniform_r05_s0")
    parser.add_argument("--ref", type=Path, default=None, help="reference (retraining) model .pt")
    parser.add_argument("--parts", default="test,forget,control,agreement")
    parser.add_argument("--out", required=True, type=Path, help="metrics JSON file to write")
    parser.add_argument("--batch", type=int, default=32, help="GPU batch size (default 32)")
    parser.add_argument("--limit", type=int, default=None, help="first N images of each view only")
    args = parser.parse_args(argv)

    import nmu.eval as ne

    parts = ne.parse_parts(args.parts)
    flip_id = None if args.flip_id in (None, "", "none") else args.flip_id
    metrics = ne.evaluate(
        args.model, flip_id, args.ref, parts,
        out_dir=args.out.parent, batch=args.batch, limit=args.limit,
    )  # fmt: skip
    ne.save_metrics(metrics, args.out)
    print(ne.format_table(metrics))
    print(f"Wrote {args.out} (per-class AP is in the file).")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
