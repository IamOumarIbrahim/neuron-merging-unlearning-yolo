"""Projection report for H3.3: how much of a weight update Fold removes.

Usage:
  pixi run python scripts/projection_report.py --ref <reference .pt> --new <changed .pt> \
      --p 0.3 --out <report .csv> [--seed 0] [--repair none]

Both models must have the same unmerged architecture (for example the original
model and its unlearned version). The new model is clustered exactly as
`compress(new, "fold", p, repair, seed=seed)` would. For each group and producer
convolution the CSV has: gid, region, producer, n, k, delta_norm2 (|Delta|^2 of the
BN-folded weight rows), removed_share (1 - |P Delta|^2 / |Delta|^2, NaN when Delta is
0) and ari (adjusted Rand index of the clusterings of both models).
"""

import argparse
import sys
from pathlib import Path


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--ref", required=True, type=Path, help="reference model (.pt)")
    parser.add_argument("--new", required=True, type=Path, help="changed model (.pt)")
    parser.add_argument("--p", required=True, type=float, help="Fold ratio in [0, 1)")
    parser.add_argument("--out", required=True, type=Path, help="CSV file to write")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--repair", default="none", help="none (= calib clusters) or ar")
    args = parser.parse_args(argv)

    import numpy as np

    from nmu.compress.analysis import projection_report

    df = projection_report(args.ref, args.new, args.p, seed=args.seed, repair=args.repair)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_name(args.out.name + ".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(args.out)
    total = float(df["delta_norm2"].sum())
    removed = float(np.nansum(df["delta_norm2"] * df["removed_share"]))
    share = removed / total if total > 0 else float("nan")
    print(f"rows {len(df)}  groups {df['gid'].nunique()}  |Delta|^2 {total:.6g}")
    print(f"removed share (weighted by |Delta|^2) {share:.4f}  mean ARI {df['ari'].mean():.4f}")
    print(f"Wrote {args.out}.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
