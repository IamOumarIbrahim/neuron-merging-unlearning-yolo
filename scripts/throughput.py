"""Timed training for the speed test: images per second and peak GPU memory.

Usage:
  pixi run python scripts/throughput.py --model yolov8n --data <clean view yaml> \
      --epochs 3 [--cache false|ram|disk] [--batch 16] [--out results/throughput.csv]

Trains in block "throughput", always from the start, with the shared recipe
except close_mosaic=0 (a 3-epoch run would otherwise never use mosaic, which is
the slow part of the data pipeline). Writes one row per epoch to the CSV, for
epochs 2 and 3 only: epoch 1 includes start-up work. Rows are appended.

Columns: seconds = whole epoch (training and validation), images_per_second =
training images / seconds, peak_gpu_mem_gb = peak reserved GPU memory in the epoch.
Other ``--key value`` pairs override the recipe (for example ``--imgsz 320``).
"""

import argparse
import csv
import sys
from pathlib import Path

import yaml

from nmu import paths
from nmu import train as nt
from nmu.runlog import RunLog

FIELDS = ["model", "cache", "batch", "epoch", "seconds", "images_per_second", "peak_gpu_mem_gb"]
STEADY_EPOCHS = (2, 3)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--cache", default="false")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--out", type=Path, default=paths.repo_root() / "results" / "throughput.csv")
    args, extra = parser.parse_known_args(argv)
    if args.epochs < max(STEADY_EPOCHS):
        parser.error(f"--epochs must be at least {max(STEADY_EPOCHS)}")
    cache = yaml.safe_load(args.cache)  # false, "ram" or "disk"
    if cache not in (False, "ram", "disk"):
        parser.error("--cache must be false, ram or disk")

    paths.setup_ultralytics()
    import torch
    from ultralytics import YOLO

    run_id = f"throughput-{args.model}-cache_{args.cache}-b{args.batch}"
    nt.remove_run("throughput", run_id)
    overrides = {"cache": cache, "batch": args.batch, "close_mosaic": 0, **nt.parse_overrides(extra)}
    cfg = nt._merged_config(run_id, args.model, args.data, 0, args.epochs, "throughput", overrides)
    folder = nt.run_dir("throughput", run_id)
    rows = []

    def epoch_start(trainer):
        torch.cuda.reset_peak_memory_stats()

    def epoch_end(trainer):
        epoch = trainer.epoch + 1
        if epoch in STEADY_EPOCHS:
            seconds = trainer.epoch_time
            rows.append({
                "model": args.model, "cache": cache, "batch": args.batch, "epoch": epoch,
                "seconds": round(seconds, 3),
                "images_per_second": round(len(trainer.train_loader.dataset) / seconds, 2),
                "peak_gpu_mem_gb": round(torch.cuda.max_memory_reserved() / 2**30, 3),
            })  # fmt: skip

    with RunLog(folder, cfg):
        model = YOLO(paths.pretrained(f"{args.model}.pt"))
        model.add_callback("on_train_epoch_start", epoch_start)
        model.add_callback("on_fit_epoch_end", epoch_end)
        model.train(**nt._ultralytics_args(cfg, folder))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    new_file = not args.out.is_file()
    with open(args.out, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
