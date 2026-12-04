"""Build the class pairs for class-confusion flips from a trained model.

Runs Ultralytics validation of the model on the `val` view, takes the
confusion matrix (metrics.confusion_matrix.matrix), writes
release/partner_confusion.csv and release/partner_map.json, and prints the
10 pairs with class names.

Usage:
  pixi run python scripts/build_partner_map.py --weights <path to last.pt> --source-run <run id>
"""

import argparse
import re
import sys
from pathlib import Path

from nmu import flips, paths
from nmu.data import voc


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--weights", type=Path, required=True, help="trained model (last.pt)")
    parser.add_argument("--source-run", required=True, help="run ID of that model")
    parser.add_argument("--out-dir", type=Path, default=None, help="default: release/")
    parser.add_argument("--imgsz", type=int, default=None, help="default: the training size")
    parser.add_argument(
        "--conf", type=float, default=None, help="default: the Ultralytics validation default"
    )
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    if not args.weights.is_file():
        sys.exit(f"{args.weights} does not exist.")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", args.source_run):
        sys.exit("--source-run must use letters, digits, '_', '-' and '.' only.")
    data = paths.views_dir() / "val.yaml"
    if not data.is_file():
        sys.exit("The view 'val' is missing. Run: pixi run python scripts/prepare_voc.py")

    paths.setup_ultralytics()
    import ultralytics
    from ultralytics import YOLO

    model = YOLO(str(args.weights))
    names = [model.names[i] for i in range(len(model.names))]
    if names != voc.CLASS_NAMES:
        sys.exit("The model's classes are not the 20 VOC classes in the Ultralytics order.")

    used: dict = {}

    def keep_settings(validator) -> None:
        used.update(conf=float(validator.args.conf), imgsz=int(validator.args.imgsz))

    model.add_callback("on_val_end", keep_settings)
    options = {
        "data": str(data),
        "split": "val",
        "batch": args.batch,
        "device": args.device,
        "workers": args.workers,
        "plots": True,  # Ultralytics fills the confusion matrix only when plots is on
        "project": str(paths.runs_dir() / "partner_map"),
        "name": args.source_run,
        "exist_ok": True,
        "verbose": False,
    }
    if args.imgsz is not None:
        options["imgsz"] = args.imgsz
    if args.conf is not None:
        options["conf"] = args.conf
    metrics = model.val(**options)

    validation = {
        "view": "val",
        "conf": used.get("conf"),
        "iou_match": 0.5,  # ConfusionMatrix.process_batch default
        "imgsz": used.get("imgsz"),
        "ultralytics": ultralytics.__version__,
    }
    json_path = flips.write_partner_map(
        metrics.confusion_matrix.matrix, args.source_run, args.out_dir, validation
    )
    partner_map = flips.load_partner_map(json_path)
    print(f"Wrote {json_path} and {json_path.parent / 'partner_confusion.csv'}.")
    print("The 10 class pairs:")
    for a, b in sorted((a, b) for a, b in partner_map.items() if a < b):
        print(f"  {a:2d} {voc.CLASS_NAMES[a]} - {b:2d} {voc.CLASS_NAMES[b]}")


if __name__ == "__main__":
    main()
