"""Download PASCAL VOC, convert it to YOLO format, build the splits and the base views.

Usage: pixi run python scripts/prepare_voc.py [--force]
Safe to run again: when everything exists, it does nothing.
"""

import argparse

from nmu.data import voc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="redo conversion and splits")
    args = parser.parse_args()
    voc.prepare(force=args.force)
    print("VOC is ready.")


if __name__ == "__main__":
    main()
