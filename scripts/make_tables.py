"""Make the result tables in results/ from results/tidy_runs.csv (run collect_results.py first).

Usage:
  pixi run python scripts/make_tables.py [--out results] [--no-bootstrap] [--map-bootstrap]

Writes headline_<model>.csv, hypotheses.csv, relapse.csv, mechanism.csv, curves_*.csv and
single_model_ci.csv (spec Sections 4, 9.8, 11 and 12). Reads the data root (read only) for
the per-image files of the bootstrap and for the projection reports. CPU only.

Bootstrap: BLP quantities get the hierarchical bootstrap (10,000 resamples; per seed 1,000
image-level resamples) by default. Test mAP50-95 needs Ultralytics' AP per resample (about
0.15 s each), so it runs only with --map-bootstrap; its replicates are cached in
results/.cache/ (not tracked).

Exit codes: 0 written, 1 bad input.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from nmu import paths


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    results = paths.repo_root() / "results"
    p.add_argument("--tidy", type=Path, default=results / "tidy_runs.csv")
    p.add_argument("--out", type=Path, default=results, help="output folder")
    p.add_argument("--root", type=Path, default=None, help="data root (default NM_DATA_ROOT)")
    p.add_argument("--no-bootstrap", action="store_true", help="no hierarchical bootstrap at all")
    p.add_argument("--map-bootstrap", action="store_true", help="also bootstrap test mAP (slow)")
    p.add_argument("--cache", type=Path, default=results / ".cache", help="mAP replicate cache")
    p.add_argument("--quiet", action="store_true", help="print only the summary")
    return p


def main(argv: list[str]) -> int:
    args = build_parser().parse_args(argv)
    from nmu.analysis import tables as T
    from nmu.analysis.collect import data_root

    if not args.tidy.is_file():
        print(f"error: {args.tidy} does not exist. Run scripts/collect_results.py first.",
              file=sys.stderr)  # fmt: skip
        return 1
    messages: list[str] = []
    log = messages.append if args.quiet else print
    try:
        root = args.root or data_root()
    except RuntimeError as err:
        print(f"note: no data root ({err}); bootstrap and projection skipped.", file=sys.stderr)
        root = None
    ctx = T.Ctx(T.read_tidy(args.tidy), root=root, log=log, boot_blp=not args.no_bootstrap,
                boot_map=args.map_bootstrap and not args.no_bootstrap, cache_dir=args.cache)  # fmt: skip
    try:
        tables = T.build_all(ctx)
        written = T.write_all(tables, args.out)
    except ValueError as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    for path in written:
        print(f"{path.name}: {len(tables[path.stem])} rows")
    hyp = tables["hypotheses"]
    for _, row in hyp[hyp["level"] == "hypothesis"].iterrows():
        print(f"  {row['hypothesis']:<5} {row['decision']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
