"""Compress one model and save it (spec Sections 9.4 to 9.6).

Usage:
  pixi run python scripts/compress.py --model <model .pt> --method bn_prune --p 0.3 \
      --repair calib --out <compressed .pt> [--region all] [--seed 0] [--calib-view VIEW]

Methods: bn_prune, int8, int4 (and the merging methods of M06b once registered).
Repair: none or calib. calib recomputes the BatchNorm statistics on 512 images of
--calib-view. Without --calib-view, the retain view of the model's flip set is used
(found in the model path, for example confusion_r10_s0 gives retain_r10_s0), and
smoke64 for the M04 smoke models.
The report (per group: n, k, skipped) is stored in the checkpoint under "nmu" and
written next to it as <out>.json.
"""

import argparse
import json
import re
import sys
from pathlib import Path


def default_calib_view(model_path: Path) -> str | None:
    text = str(model_path)
    m = re.search(r"(?:uniform|confusion)_r(\d{2})_s(\d+)", text)
    if m:
        return f"retain_r{m.group(1)}_s{m.group(2)}"
    if re.search(r"(^|[/\\])smoke-", text):
        return "smoke64"
    return None


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--model", required=True, type=Path, help="model checkpoint (.pt)")
    parser.add_argument("--method", required=True, help="bn_prune, int8, int4, ...")
    parser.add_argument("--p", required=True, type=float, help="compression ratio in [0, 1)")
    parser.add_argument("--repair", required=True, help="none or calib")
    parser.add_argument("--region", default="all", help="all, backbone, neck or head")
    parser.add_argument("--out", required=True, type=Path, help="compressed model (.pt) to write")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--calib-view", default=None, help="view of the calibration images")
    parser.add_argument("--calib-batch", type=int, default=32)
    args = parser.parse_args(argv)

    import nmu.compress as nc
    from nmu.compress.repair import calib_ids

    ids = None
    if args.repair == "calib":
        view = args.calib_view or default_calib_view(args.model)
        if view is None:
            parser.error("--repair calib needs --calib-view (no flip set in the model path).")
        ids = calib_ids(view, seed=args.seed)
    model, report = nc.compress(
        args.model, args.method, args.p, args.repair, calib_ids=ids, region=args.region,
        seed=args.seed, calib_batch=args.calib_batch,
    )  # fmt: skip
    report["model_file"] = args.model.name
    report["calib_n"] = len(ids) if ids else 0
    nc.save_model(model, args.out, report)
    side = args.out.with_name(args.out.name + ".json")
    side.write_text(json.dumps(report, indent=2) + "\n")
    done = [g for g in report["groups"] if not g["skipped"]]
    skipped = [g for g in report["groups"] if g["skipped"]]
    print(f"method {report['method']}  p {report['p']}  repair {report['repair']}  "
          f"region {report['region']}")  # fmt: skip
    print(f"params {report['params_before']:,} -> {report['params_after']:,} "
          f"({report['params_after'] / report['params_before']:.3f})")  # fmt: skip
    print(f"groups compressed {len(done)}, skipped {len(skipped)}"
          + "".join(f"\n  skipped gid {g['gid']} ({g['root']}, n={g['n']}): {g['reason']}"
                    for g in skipped if g["reason"] != "region"))  # fmt: skip
    print(f"wall {report['wall_s']:.1f} s")
    print(f"Wrote {args.out} and {side.name}.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
