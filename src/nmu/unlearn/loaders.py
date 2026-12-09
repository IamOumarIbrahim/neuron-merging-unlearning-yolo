"""Training data for the unlearning loops (spec Section 9.3).

Two loaders with the Ultralytics training augmentation, mosaic and mixup off
(what Ultralytics uses after ``close_mosaic``), shuffled from the run seed:

* retain: the view ``retain_r<rate>_s<seed>`` (clean labels, no forget image),
* forget: the view ``forget_bad_<flip_id>`` (the forget images with their bad labels).

The rate and seed of the retain view come from the flip ID. The ``seed`` argument
only orders the batches and drives the augmentation.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

from nmu import paths
from nmu.eval import run

# Augmentation settings that differ from the Ultralytics defaults.
AUGMENT = {"mosaic": 0.0, "mixup": 0.0, "cutmix": 0.0, "copy_paste": 0.0}
FORGET_WORKERS = 2


@dataclass(frozen=True)
class UnlearnData:
    """The views one unlearning run reads.

    ``train_view`` is the original model's training data (bad labels on the forget
    images). SSD samples its general Fisher images from it.
    """

    retain_view: str
    forget_view: str
    train_view: str
    imgsz: int = run.IMGSZ

    def forget_ids(self) -> list[str]:
        return run.view_image_ids(self.forget_view)


def data_for(flip_id: str) -> UnlearnData:
    """The study views of a flip set: ``retain_r<rate>_s<seed>``, ``forget_bad_<id>``, ``<id>``."""
    from nmu import flips

    _, rate, seed = flips.parse_flip_id(flip_id)
    if rate == 1.0:
        raise ValueError(f"{flip_id} is a control set, not a forget set.")
    return UnlearnData(flips.retain_id(rate, seed), f"forget_bad_{flip_id}", flip_id)


def resolve_data(flip_id: str | None, data: UnlearnData | None) -> UnlearnData:
    if data is not None:
        return data
    if flip_id is None:
        raise ValueError("Give a flip_id or an UnlearnData.")
    return data_for(flip_id)


def image_id(path: str | Path) -> str:
    """Image ID of a view image path."""
    return Path(path).stem


def view_yaml(view_id: str) -> Path:
    path = paths.views_dir() / f"{view_id}.yaml"
    if not path.is_file():
        raise FileNotFoundError(
            f"View {view_id} has no dataset file {path}. Build the views of the flip set "
            "first (scripts/make_flips.py)."
        )
    return path


def check_disjoint(data: UnlearnData) -> None:
    """Raise if the retain view holds a forget image (it would teach the bad label back)."""
    forget = set(data.forget_ids())
    if not forget:
        raise ValueError(f"The forget view {data.forget_view} has no images.")
    clash = sorted(forget & set(run.view_image_ids(data.retain_view)))
    if clash:
        raise ValueError(
            f"The retain view {data.retain_view} holds {len(clash)} forget images "
            f"(for example {clash[0]}). Retain batches must never contain a forget image."
        )


def build_dataset(view_id: str, imgsz: int, augment: bool = True):
    """Ultralytics ``YOLODataset`` of a view: training augmentation without mosaic and mixup."""
    run.ultralytics_ready()
    from ultralytics.cfg import DEFAULT_CFG, get_cfg
    from ultralytics.data.build import build_yolo_dataset
    from ultralytics.data.utils import check_det_dataset

    yaml_path = view_yaml(view_id)
    cfg = get_cfg(DEFAULT_CFG, {"imgsz": imgsz, "cache": False, **AUGMENT})
    data = check_det_dataset(str(yaml_path))
    images = str(paths.views_dir() / view_id / "images")
    mode = "train" if augment else "val"
    return build_yolo_dataset(cfg, images, 16, data, mode=mode, rect=False, stride=32)


def _loader(dataset, batch: int, workers: int, seed: int) -> torch.utils.data.DataLoader:
    from ultralytics.data.build import seed_worker

    gen = torch.Generator()
    gen.manual_seed(int(seed))
    workers = max(0, min(int(workers), -(-len(dataset) // batch)))  # never more than batches
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=min(batch, len(dataset)),
        shuffle=True,
        num_workers=workers,
        persistent_workers=workers > 0,
        pin_memory=torch.cuda.is_available(),
        collate_fn=dataset.collate_fn,
        worker_init_fn=seed_worker,
        generator=gen,
        drop_last=False,
    )


def default_workers() -> int:
    from nmu.train import load_recipe

    return int(load_recipe().get("workers", 8))


def make_loaders(
    flip_id: str | None,
    seed: int,
    batch: int = 16,
    *,
    data: UnlearnData | None = None,
    imgsz: int | None = None,
    workers: int | None = None,
) -> tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader]:
    """(retain loader, forget loader) for a flip set, or for the views in ``data``.

    Both shuffle with their own generator: the retain loader from ``seed``, the
    forget loader from ``seed + 1``. Raises if the retain view holds a forget image.
    """
    data = resolve_data(flip_id, data)
    check_disjoint(data)
    size = imgsz or data.imgsz
    workers = default_workers() if workers is None else workers
    retain = _loader(build_dataset(data.retain_view, size), batch, workers, seed)
    forget_workers = min(workers, FORGET_WORKERS)
    forget = _loader(build_dataset(data.forget_view, size), batch, forget_workers, seed + 1)
    return retain, forget


def cycle(loader):
    """Batches of ``loader`` forever, a new shuffle each pass."""
    while True:
        yield from loader
