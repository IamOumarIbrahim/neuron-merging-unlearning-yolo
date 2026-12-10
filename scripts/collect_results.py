"""Collect every logged run into results/tidy_runs.csv and list missing jobs in results/missing.csv.

Usage:
  pixi run python scripts/collect_results.py [--out results] [--root DATA_ROOT] [--quiet]

Reads the data root (NM_DATA_ROOT, read only), the block files configs/experiments/*.yaml,
configs/experiments/ratios.yaml, configs/unlearn/*.yaml and the queue database (opened
read only). Writes two CSV files with no absolute path in them:

  tidy_runs.csv  one row per finished model and evaluation (shares in points, *_pts)
  missing.csv    every expected job whose outputs are not all finished, with its
                 state in the queue

Exit codes: 0 written, 1 bad input (for example, no data root).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from nmu import paths


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--out", type=Path, default=paths.repo_root() / "results", help="output folder")
    p.add_argument("--root", type=Path, default=None, help="data root (default NM_DATA_ROOT)")
    p.add_argument("--queue-db", type=Path, default=None, help="queue database (default: data root)")
    p.add_argument("--quiet", action="store_true", help="print only the summary")
    return p


def main(argv: list[str]) -> int:
    args = build_parser().parse_args(argv)
    from nmu.analysis import collect as c
    from nmu.analysis.collect import has_absolute_path

    messages: list[str] = []
    log = messages.append if args.quiet else print
    try:
        root = args.root or c.data_root()
        jobs = c.expected_jobs()
        ratios = c.read_ratios()
        tidy = c.collect(root, ratios=ratios, blocks_of=c.model_blocks(jobs, ratios), log=log)
        queue = c.queue_rows(args.queue_db or Path(root) / "queue" / "queue.sqlite")
        miss = c.missing(jobs, root, ratios=ratios, queue=queue)
    except (RuntimeError, ValueError, FileNotFoundError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    args.out.mkdir(parents=True, exist_ok=True)
    for name, table in (("tidy_runs", tidy), ("missing", miss)):
        if has_absolute_path(table):
            print(f"error: {name} holds an absolute path; nothing written.", file=sys.stderr)
            return 1
        table.to_csv(args.out / f"{name}.csv", index=False, float_format="%.6g")
    n_jobs = len({j.id for j in jobs})
    print(f"tidy_runs.csv: {len(tidy)} rows, {tidy['id'].nunique() if len(tidy) else 0} models")
    print(f"missing.csv: {len(miss)} of {n_jobs} expected jobs not finished "
          f"({miss['est_hours'].sum():.1f} estimated GPU-hours)")
    if len(miss):
        counts = miss.groupby(["block", "queue_status"]).size()
        for (block, status), n in counts.items():
            print(f"  {block:<4} {status:<13} {n}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
