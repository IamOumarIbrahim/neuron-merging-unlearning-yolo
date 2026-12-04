"""Make the bad-label sets: release files in release/flips/ and the dataset views.

Usage:
  pixi run python scripts/make_flips.py --all
  pixi run python scripts/make_flips.py --flip-id uniform_r05_s0

--all makes every set of the study: the flip sets, the retain sets and the
control sets. Without release/partner_map.json it makes everything except the
class-confusion sets. --flip-id makes one flip set (with its retain set), one
control set (control_uniform_s0) or one retain set (retain_r05_s0).

Safe to run again: files and views that are already right are not touched.
"""

import argparse
import itertools
import sys

from nmu import flips, paths


def _views_text(built: dict[str, bool]) -> str:
    n_built = sum(built.values())
    return f"views: {n_built} built, {len(built) - n_built} unchanged"


def make_set(name: str, partner_map: dict[int, int] | None) -> flips.FlipSet:
    flip_type, rate, seed = flips.parse_flip_id(name)
    if rate == 1.0:
        fs = flips.make_control(flip_type, seed, partner_map)
    else:
        fs = flips.make_flipset(flip_type, rate, seed, partner_map)
    flips.write_release(fs)
    built = flips.build_views(fs)
    print(
        f"{fs.flip_id}: {len(fs.forget_ids)} images, {len(fs.bad_labels)} bad boxes, "
        f"{_views_text(built)}"
    )
    return fs


def make_retain(rate: float, seed: int) -> None:
    path = flips.write_retain(rate, seed)
    built = flips.build_retain_view(rate, seed)
    n = len(path.read_text().split())
    print(f"{flips.retain_id(rate, seed)}: {n} images, {_views_text({'r': built})}")


def check_study(made: dict[str, flips.FlipSet]) -> None:
    """Rates nest for each seed, and both flip types share images. Stops on failure."""
    for seed in {fs.seed for fs in made.values() if not fs.is_control}:
        sets = [set(flips.select_forget(r, seed)) for r in flips.STUDY_RATES]
        if not all(a < b for a, b in itertools.pairwise(sets)):
            sys.exit(f"Seed {seed}: the forget sets of the rates are not nested.")
    for fs in made.values():
        twin = made.get(fs.flip_id.replace("uniform", "confusion", 1))
        if fs.flip_type == "uniform" and twin is not None and twin.forget_ids != fs.forget_ids:
            sys.exit(f"{fs.flip_id} and {twin.flip_id} use different images.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--all", action="store_true", help="make every set of the study")
    group.add_argument("--flip-id", help="make one set, for example confusion_r10_s3")
    args = parser.parse_args()

    pm_path = paths.release_dir() / "partner_map.json"
    partner_map = flips.load_partner_map(pm_path) if pm_path.is_file() else None
    sums = flips.flips_dir() / "SHA256SUMS"
    before = sums.read_bytes() if sums.is_file() else None
    waiting = False
    made: dict[str, flips.FlipSet] = {}

    if args.all:
        for name in flips.study_flip_ids():
            if name.startswith("confusion") and partner_map is None:
                waiting = True
                continue
            made[name] = make_set(name, partner_map)
        for rate, seed in flips.study_retain():
            make_retain(rate, seed)
        for flip_type, seed in flips.study_controls():
            if flip_type == "confusion" and partner_map is None:
                waiting = True
                continue
            name = flips.flip_id(flip_type, 1.0, seed)
            made[name] = make_set(name, partner_map)
        check_study(made)
    elif args.flip_id.startswith("retain_"):
        make_retain(*flips.parse_retain_id(args.flip_id))
    else:
        flip_type, rate, seed = flips.parse_flip_id(args.flip_id)
        if flip_type == "confusion" and partner_map is None:
            sys.exit(
                f"{args.flip_id} needs release/partner_map.json. "
                "Build it with scripts/build_partner_map.py first."
            )
        make_set(args.flip_id, partner_map)
        if rate != 1.0:
            make_retain(rate, seed)

    flips.write_checksums()
    changed = sums.read_bytes() != before
    print(f"release/flips/: {'changed' if changed else 'no change'}.")
    if waiting:
        print(
            "The class-confusion sets wait for release/partner_map.json: build it with "
            "scripts/build_partner_map.py, then run this script again."
        )


if __name__ == "__main__":
    main()
