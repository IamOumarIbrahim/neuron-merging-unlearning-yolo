"""Dataset views: an Ultralytics dataset made from any image IDs and any labels.

A view is a folder with links to the images and its own label files::

    views/<view_id>/images/<image_id>.jpg   (links, never copies)
    views/<view_id>/labels/<image_id>.txt
    views/<view_id>.yaml

Ultralytics finds a label by replacing the last ``/images/`` in the image path
with ``/labels/``. It does not resolve links, so it reads the view's own labels.
"""

from __future__ import annotations

import os
import shutil
import uuid
from pathlib import Path

import numpy as np
import yaml

from nmu import paths
from nmu.data import voc

_LINK_MODE: str | None = None


def _try(mode: str, src: Path, dst: Path) -> None:
    if mode == "symlink":
        os.symlink(src, dst)
    else:
        os.link(src, dst)


def link_mode() -> str:
    """``"symlink"`` or ``"hardlink"``, whichever works on the data disk. Tested once."""
    global _LINK_MODE
    if _LINK_MODE is not None:
        return _LINK_MODE
    folder = paths.voc_dir()
    probe = folder / f"_linkprobe_{uuid.uuid4().hex}"
    src = probe.with_suffix(".src")
    errors = {}
    try:
        src.write_bytes(b"probe")
        for mode in ("symlink", "hardlink"):
            dst = probe.with_suffix(f".{mode}")
            try:
                _try(mode, src, dst)
                if dst.read_bytes() == b"probe":
                    _LINK_MODE = mode
                    return mode
                errors[mode] = "link does not open the same bytes"
            except OSError as exc:
                errors[mode] = str(exc)
            finally:
                dst.unlink(missing_ok=True)
    finally:
        src.unlink(missing_ok=True)
    raise RuntimeError(
        f"Neither symbolic links nor hard links work in {folder} ({errors}). "
        "Views never copy images. Use a data disk that supports links."
    )


def _link(src: Path, dst: Path) -> None:
    """Link ``dst`` to the image ``src``. Never copies."""
    mode = link_mode()
    try:
        _try(mode, src.resolve(), dst)
    except OSError as exc:
        raise RuntimeError(f"Cannot make a {mode} {dst} -> {src}: {exc}") from exc


def _check_view_id(view_id: str) -> None:
    if not view_id or view_id in (".", "..") or any(c in view_id for c in "/\\ \t\n"):
        raise ValueError(f"Bad view_id {view_id!r}: use letters, digits, '_' and '-' only.")


def _label_text(arr: np.ndarray) -> str:
    arr = np.asarray(arr)
    if arr.size == 0:
        return ""
    if arr.ndim != 2 or arr.shape[1] != 5:
        raise ValueError(f"Labels must have shape (n, 5), got {arr.shape}.")
    lines = []
    for row in arr:
        coords = " ".join(np.format_float_positional(np.float32(v), trim="-") for v in row[1:])
        lines.append(f"{int(row[0])} {coords}\n")
    return "".join(lines)


def make_view(
    view_id: str,
    image_ids: list[str],
    labels: dict[str, np.ndarray] | None = None,
    val_view: str = "val",
) -> Path:
    """(Re)build a view and return the path of its dataset YAML.

    ``labels`` None means the clean labels. Otherwise ``labels[image_id]`` must
    exist for every ID. The validation images come from the view ``val_view``,
    which must exist already (or be this view itself).
    """
    _check_view_id(view_id)
    _check_view_id(val_view)
    image_ids = list(image_ids)
    if len(set(image_ids)) != len(image_ids):
        raise ValueError("image_ids has duplicates.")
    if labels is not None:
        missing = [i for i in image_ids if i not in labels]
        if missing:
            raise ValueError(f"labels is missing {len(missing)} IDs, for example {missing[0]}.")
    root = paths.views_dir()
    if val_view != view_id and not (root / val_view / "images").is_dir():
        raise FileNotFoundError(f"val_view {val_view!r} does not exist. Build it first.")
    link_mode()  # fail early, before anything is deleted

    view = root / view_id
    if view.exists():
        shutil.rmtree(view)  # removes links, never the images they point to
    (view / "images").mkdir(parents=True)
    (view / "labels").mkdir()

    clean = paths.voc_dir() / "labels_clean"
    for image_id in image_ids:
        _link(voc.image_path(image_id), view / "images" / f"{image_id}.jpg")
        target = view / "labels" / f"{image_id}.txt"
        if labels is None:
            shutil.copyfile(clean / f"{image_id}.txt", target)
        else:
            target.write_text(_label_text(labels[image_id]))

    yaml_path = root / f"{view_id}.yaml"
    yaml_path.write_text(_yaml_text(view_id, val_view))
    return yaml_path


def _yaml_text(view_id: str, val_view: str) -> str:
    root = paths.views_dir()
    cfg = {
        "train": str(root / view_id / "images"),
        "val": str(root / val_view / "images"),
        "nc": len(voc.CLASS_NAMES),
        "names": list(voc.CLASS_NAMES),
    }
    return yaml.safe_dump(cfg, sort_keys=False)


def view_matches(
    view_id: str,
    image_ids: list[str],
    labels: dict[str, np.ndarray] | None = None,
    val_view: str = "val",
) -> bool:
    """True if the view exists and is exactly what ``make_view`` would build now.

    Checks the YAML, the set of images and labels, that every image is a link to
    the right VOC image, and every label file byte by byte.
    """
    _check_view_id(view_id)
    _check_view_id(val_view)
    root = paths.views_dir()
    view = root / view_id
    image_ids = list(image_ids)
    if val_view != view_id and not (root / val_view / "images").is_dir():
        return False
    clean = paths.voc_dir() / "labels_clean"
    try:
        if (root / f"{view_id}.yaml").read_text() != _yaml_text(view_id, val_view):
            return False
        if sorted(os.listdir(view / "images")) != sorted(f"{i}.jpg" for i in image_ids):
            return False
        if sorted(os.listdir(view / "labels")) != sorted(f"{i}.txt" for i in image_ids):
            return False
        for image_id in image_ids:
            if not os.path.samefile(view / "images" / f"{image_id}.jpg", voc.image_path(image_id)):
                return False
            if labels is None:
                want = (clean / f"{image_id}.txt").read_bytes()
            else:
                want = _label_text(labels[image_id]).encode()
            if (view / "labels" / f"{image_id}.txt").read_bytes() != want:
                return False
    except (OSError, KeyError):
        return False
    return True


def ensure_view(
    view_id: str,
    image_ids: list[str],
    labels: dict[str, np.ndarray] | None = None,
    val_view: str = "val",
) -> tuple[Path, bool]:
    """Keep the view if it is already right, else rebuild it with ``make_view``.

    Returns (dataset YAML, rebuilt). A kept view keeps its files and its
    Ultralytics ``labels.cache``, so a run that is training on it is not
    disturbed. A rebuilt view starts without a cache.
    """
    if view_matches(view_id, image_ids, labels, val_view):
        return paths.views_dir() / f"{view_id}.yaml", False
    return make_view(view_id, image_ids, labels, val_view), True


def _view_complete(name: str, n: int) -> bool:
    root = paths.views_dir()
    folders = (root / name / "images", root / name / "labels")
    return (root / f"{name}.yaml").is_file() and all(
        f.is_dir() and sum(1 for _ in os.scandir(f)) == n for f in folders
    )


def build_base_views(force: bool = False) -> None:
    """Build ``val``, ``test`` and ``clean`` (training split, clean labels)."""
    for name, split, val_view in (
        ("val", "val", "val"),
        ("test", "test", "test"),
        ("clean", "train", "val"),
    ):
        ids = voc.split_ids(split)
        if force or not _view_complete(name, len(ids)):
            make_view(name, ids, None, val_view=val_view)
