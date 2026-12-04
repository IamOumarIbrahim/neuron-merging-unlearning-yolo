"""Train one run with the shared recipe, or run the smoke test.

Usage:
  pixi run python scripts/train.py --run-id T-yolov8n-clean_s0-e100 --model yolov8n \
      --data <view yaml> --seed 0 --epochs 100 [--block T] [--key value ...]
  pixi run python scripts/train.py --smoke

Any extra ``--key value`` pair overrides a recipe value (for example ``--imgsz 320``).
A finished run is skipped. An unfinished run resumes from ``weights/last.pt``.
--smoke trains yolov8n and yolo11n for 2 epochs on tiny views in block "smoke",
always from the start.
"""

import argparse
import json
import sys
from pathlib import Path

from nmu import train as nt

SMOKE_BLOCK = "smoke"
SMOKE_ARGS = {"imgsz": 320, "workers": 2}


def run_smoke() -> int:
    data, _ = nt.smoke_views()
    for model in ("yolov8n", "yolo11n"):
        run_id = f"smoke-{model}"
        nt.remove_run(SMOKE_BLOCK, run_id)
        out = nt.train(run_id, model, data, seed=0, epochs=2, block=SMOKE_BLOCK, **SMOKE_ARGS)
        log = json.loads((out / "run_log.json").read_text())
        metrics = json.loads((out / "metrics.json").read_text())
        print(
            f"{run_id}: wall {log['wall_s_total']:.1f} s, energy {log['energy_kwh_total']} kWh, "
            f"transfer {log['transfer']}, mAP50-95 {metrics.get('metrics/mAP50-95(B)')}"
        )
    return 0


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--run-id")
    parser.add_argument("--model")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--block", default="T")
    args, extra = parser.parse_known_args(argv)
    if args.smoke:
        return run_smoke()
    missing = [k for k in ("run_id", "model", "data", "seed", "epochs") if getattr(args, k) is None]
    if missing:
        parser.error("missing: " + ", ".join("--" + k.replace("_", "-") for k in missing))
    out = nt.train(
        args.run_id, args.model, args.data, args.seed, args.epochs, args.block,
        **nt.parse_overrides(extra),
    )  # fmt: skip
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
