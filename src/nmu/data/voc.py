"""PASCAL VOC 2007 and 2012: download, check, convert to YOLO format, split.

Every image is stored once under the data root with a global ID
(``voc07_<id>`` or ``voc12_<id>``). The split lists are small text files in
``release/splits/``.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import tarfile
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np

from nmu import paths

_OFFICIAL = "https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC"
_MIRROR = "https://github.com/ultralytics/assets/releases/download/v0.0.0"

# Fixed by the study spec. A different size means a bad download: never change it.
ARCHIVES: dict[str, dict] = {
    "VOCtrainval_06-Nov-2007.tar": {
        "bytes": 460_032_000,
        "url": f"{_OFFICIAL}/voc2007/VOCtrainval_06-Nov-2007.tar",
        "fallback": f"{_MIRROR}/VOCtrainval_06-Nov-2007.zip",
    },
    "VOCtest_06-Nov-2007.tar": {
        "bytes": 451_020_800,
        "url": f"{_OFFICIAL}/voc2007/VOCtest_06-Nov-2007.tar",
        "fallback": f"{_MIRROR}/VOCtest_06-Nov-2007.zip",
    },
    "VOCtrainval_11-May-2012.tar": {
        "bytes": 1_999_639_040,
        "url": f"{_OFFICIAL}/voc2012/VOCtrainval_11-May-2012.tar",
        "fallback": f"{_MIRROR}/VOCtrainval_11-May-2012.zip",
    },
}

_RETRIES = 5  # network tries per source; each try resumes the .part file
_CHUNK = 1 << 20
_SOURCES_HEADER = ["archive", "url_used", "bytes", "sha256"]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(_CHUNK):
            h.update(chunk)
    return h.hexdigest()


def _fetch(url: str, part: Path, expected: int | None) -> None:
    """Download ``url`` into ``part``. Resume from the bytes already there if the
    server allows it, otherwise start again. Raises on a network error."""
    have = part.stat().st_size if part.exists() else 0
    if expected is not None and have > expected:
        part.unlink()
        have = 0
    request = urllib.request.Request(url, headers={"User-Agent": "nmu-voc-download"})
    if have:
        request.add_header("Range", f"bytes={have}-")
    with urllib.request.urlopen(request, timeout=60) as response:
        if have and response.status != 206:
            have = 0  # server ignored the range: restart
        mode = "ab" if have else "wb"
        with part.open(mode) as out:
            while chunk := response.read(_CHUNK):
                out.write(chunk)


def _download_one(name: str, spec: dict, raw: Path) -> tuple[Path, str]:
    """Return (final path, url used). Bad or truncated files are never kept."""
    final = raw / name
    sidecar = raw / (name + ".json")
    part = raw / (name + ".part")
    size = spec["bytes"]

    if sidecar.exists():
        meta = json.loads(sidecar.read_text())
        known = raw / meta.get("file", name)
        if (
            known.exists()
            and known.stat().st_size == meta["bytes"]
            and known.stat().st_mtime_ns == meta["mtime_ns"]
        ):
            return known, meta["url_used"]
    if final.exists() and final.stat().st_size != size:
        print(f"{name}: size {final.stat().st_size} is not {size}. Download again.")
        final.unlink()
        sidecar.unlink(missing_ok=True)

    if not final.exists():
        sources = [spec["url"]] + ([spec["fallback"]] if spec.get("fallback") else [])
        used = None
        for url in sources:
            is_zip = url.endswith(".zip")
            for attempt in range(1, _RETRIES + 1):
                try:
                    _fetch(url, part, None if is_zip else size)
                except (OSError, urllib.error.URLError) as exc:
                    print(f"{name}: {url} try {attempt} failed: {exc}")
                    time.sleep(min(2 * attempt, 10) if _RETRIES > 1 else 0)
                    continue
                got = part.stat().st_size
                if is_zip:
                    if zipfile.is_zipfile(part) and zipfile.ZipFile(part).testzip() is None:
                        used = url
                        break
                elif got == size:
                    used = url
                    break
                print(f"{name}: got {got} bytes, expected {size}. Start again.")
                part.unlink(missing_ok=True)
            if used:
                break
            part.unlink(missing_ok=True)
        if used is None:
            raise RuntimeError(f"Could not download {name} from any source.")
        target = raw / (name if used == spec["url"] else Path(used).name)
        os.replace(part, target)
        final = target
        url_used = used
    else:
        url_used = spec["url"]

    digest = _sha256_file(final)
    sidecar.write_text(
        json.dumps(
            {
                "file": final.name,
                "bytes": final.stat().st_size,
                "sha256": digest,
                "url_used": url_used,
                "mtime_ns": final.stat().st_mtime_ns,
            }
        )
    )
    return final, url_used


def download(raw_dir: Path | None = None, csv_path: Path | None = None) -> dict[str, Path]:
    """Download and check the three VOC archives. Safe to run again and again.

    Returns archive name -> path. Writes ``release/voc_sources.csv`` with the
    columns archive, url_used, bytes, sha256.
    """
    raw = raw_dir if raw_dir is not None else paths.voc_dir() / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    result: dict[str, Path] = {}
    rows = []
    for name in sorted(ARCHIVES):
        path, url_used = _download_one(name, ARCHIVES[name], raw)
        meta = json.loads((raw / (name + ".json")).read_text())
        result[name] = path
        rows.append([name, url_used, meta["bytes"], meta["sha256"]])
    out = csv_path if csv_path is not None else paths.release_dir() / "voc_sources.csv"
    with out.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(_SOURCES_HEADER)
        writer.writerows(rows)
    return result


# ---------------------------------------------------------------------------
# Classes, boxes, annotations
# ---------------------------------------------------------------------------

# Same order as the Ultralytics VOC.yaml (0 = aeroplane ... 19 = tvmonitor).
CLASS_NAMES: list[str] = [
    "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat", "chair", "cow",
    "diningtable", "dog", "horse", "motorbike", "person", "pottedplant", "sheep", "sofa",
    "train", "tvmonitor",
]  # fmt: skip

EXPECTED_COUNTS = {"voc07_trainval": 5011, "voc12_trainval": 11540, "voc07_test": 4952}
VAL_FRACTION = 0.1
SPLIT_SEED = 0


def convert_box(size, box):
    """VOC box to normalised YOLO (x, y, w, h).

    ``size`` is (width, height). ``box`` is [xmin, xmax, ymin, ymax].
    Copied from the ``convert_box`` formula inside the Ultralytics
    ``cfg/datasets/VOC.yaml`` download script (version 8.4.226). It subtracts 1
    from the centre because VOC pixels start at 1.
    """
    dw, dh = 1.0 / size[0], 1.0 / size[1]
    x, y, w, h = (box[0] + box[1]) / 2.0 - 1, (box[2] + box[3]) / 2.0 - 1, box[1] - box[0], box[3] - box[2]
    return x * dw, y * dh, w * dw, h * dh


def parse_annotation(xml_path: Path) -> tuple[list[tuple], list[tuple]]:
    """Return (kept, difficult). Each row is (class, x, y, w, h).

    Difficult objects go to the second list. A missing ``difficult`` tag counts
    as 0. Objects of unknown classes are dropped, as in the Ultralytics script.
    """
    root = ET.parse(xml_path).getroot()
    size = root.find("size")
    width, height = int(size.find("width").text), int(size.find("height").text)
    kept: list[tuple] = []
    difficult: list[tuple] = []
    for obj in root.iter("object"):
        name = obj.find("name").text
        if name not in CLASS_NAMES:
            continue
        flag = obj.find("difficult")
        is_difficult = flag is not None and int(flag.text) == 1
        xmlbox = obj.find("bndbox")
        coords = [float(xmlbox.find(k).text) for k in ("xmin", "xmax", "ymin", "ymax")]
        row = (CLASS_NAMES.index(name), *convert_box((width, height), coords))
        (difficult if is_difficult else kept).append(row)
    return kept, difficult


def _label_text(rows) -> str:
    return "".join(" ".join(str(a) for a in row) + "\n" for row in rows)


# ---------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------


def compute_splits(pool_ids: list[str], test_ids: list[str]) -> dict[str, list[str]]:
    """Fixed splits: 10% of the sorted pool is validation (seed 0), the rest is training."""
    pool = sorted(pool_ids)
    test = sorted(test_ids)
    if len(set(pool)) != len(pool) or len(set(test)) != len(test):
        raise ValueError("Duplicate image IDs in a list.")
    if set(pool) & set(test):
        raise ValueError("Pool and test overlap: test images would leak into training.")
    rng = np.random.default_rng(SPLIT_SEED)
    shuffled = np.array(pool)
    rng.shuffle(shuffled)
    n_val = round(VAL_FRACTION * len(pool))
    val = sorted(shuffled[:n_val].tolist())
    train = sorted(shuffled[n_val:].tolist())
    return {"pool": pool, "train": train, "val": val, "test": test}


def write_splits(splits: dict[str, list[str]], out_dir: Path, root: Path | None = None) -> None:
    """Write pool/train/val/test lists and SHA256SUMS (paths relative to ``root``)."""
    root = root if root is not None else paths.repo_root()
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = []
    for name in ("pool", "train", "val", "test"):
        data = "".join(i + "\n" for i in splits[name]).encode()
        target = out_dir / f"{name}.txt"
        if not target.exists() or target.read_bytes() != data:
            target.write_bytes(data)
        lines.append(f"{hashlib.sha256(data).hexdigest()}  {target.relative_to(root).as_posix()}\n")
    sums = out_dir / "SHA256SUMS"
    text = "".join(lines)
    if not sums.exists() or sums.read_text() != text:
        sums.write_text(text)


def split_ids(name: str) -> list[str]:
    """Sorted image IDs of ``train``, ``val``, ``test`` or ``pool``."""
    if name not in ("train", "val", "test", "pool"):
        raise ValueError(f"Unknown split {name!r}. Use train, val, test or pool.")
    f = paths.release_dir() / "splits" / f"{name}.txt"
    if not f.is_file():
        raise FileNotFoundError(f"{f} is missing. Run: pixi run python scripts/prepare_voc.py")
    return f.read_text().split()


def image_path(image_id: str) -> Path:
    return paths.voc_dir() / "images" / f"{image_id}.jpg"


def read_labels(image_id: str) -> np.ndarray:
    """Clean labels of one image: float32 array (n, 5), columns class x y w h."""
    text = (paths.voc_dir() / "labels_clean" / f"{image_id}.txt").read_text()
    values = text.split()
    if not values:
        return np.zeros((0, 5), dtype=np.float32)
    return np.array(values, dtype=np.float64).reshape(-1, 5).astype(np.float32)


# ---------------------------------------------------------------------------
# Unpack and convert
# ---------------------------------------------------------------------------

_KEEP_LISTS = ("trainval.txt", "test.txt")


def _wanted(member: str) -> bool:
    parts = member.strip("/").split("/")
    if "JPEGImages" in parts or "Annotations" in parts:
        return True
    return len(parts) >= 2 and parts[-2] == "Main" and parts[-1] in _KEEP_LISTS


def _unpack(archive: Path, raw: Path) -> None:
    """Unpack the images, annotations and wanted lists into ``raw`` (VOCdevkit/...)."""
    marker = raw / (archive.name + ".unpacked")
    if marker.exists():
        return
    print(f"Unpacking {archive.name} ...")
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as z:
            for info in z.infolist():
                if _wanted(info.filename) and not info.is_dir():
                    z.extract(info, raw)
    else:
        with tarfile.open(archive) as t:
            members = [m for m in t.getmembers() if m.isfile() and _wanted(m.name)]
            t.extractall(raw, members=members, filter="data")
    marker.write_text("ok\n")


def _devkit_ids(raw: Path) -> dict[str, list[str]]:
    out = {}
    for key, year, name in (
        ("voc07_trainval", "2007", "trainval"),
        ("voc12_trainval", "2012", "trainval"),
        ("voc07_test", "2007", "test"),
    ):
        f = raw / "VOCdevkit" / f"VOC{year}" / "ImageSets" / "Main" / f"{name}.txt"
        out[key] = f.read_text().split()
    return out


def _all_ids(splits_dir: Path) -> list[str]:
    ids = []
    for name in ("pool", "test"):
        f = splits_dir / f"{name}.txt"
        if f.is_file():
            ids += f.read_text().split()
    return ids


def _is_prepared(voc: Path, splits_dir: Path) -> bool:
    """True when every output exists. Cheap: only looks at folder listings."""
    for name in ("pool", "train", "val", "test", "SHA256SUMS"):
        if not (splits_dir / (name if name == "SHA256SUMS" else name + ".txt")).is_file():
            return False
    ids = _all_ids(splits_dir)
    if len(ids) != sum(EXPECTED_COUNTS.values()):
        return False
    for sub, ext in (("images", ".jpg"), ("labels_clean", ".txt"), ("difficult", ".txt")):
        folder = voc / sub
        if not folder.is_dir():
            return False
        have = {e.name for e in os.scandir(folder)}
        if any(i + ext not in have for i in ids):
            return False
    if not (
        (paths.repo_root() / "results" / "data_counts.csv").is_file()
        and (paths.release_dir() / "voc_sources.csv").is_file()
    ):
        return False
    from nmu import views

    return all(
        views._view_complete(name, len((splits_dir / f"{split}.txt").read_text().split()))
        for name, split in (("val", "val"), ("test", "test"), ("clean", "train"))
    )


def _write_if_changed(path: Path, text: str) -> None:
    if not path.exists() or path.read_text() != text:
        path.write_text(text)


def _store_image(src: Path, dst: Path) -> None:
    if dst.exists() and dst.stat().st_size == src.stat().st_size:
        return
    tmp = dst.with_suffix(".jpg.tmp")
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def _global(image_id_raw: str, year: str) -> str:
    return f"voc{year[2:]}_{image_id_raw}"


def _write_counts(splits: dict[str, list[str]], voc: Path) -> None:
    rows = []
    for name in ("train", "val", "test"):
        per_class = np.zeros(len(CLASS_NAMES), dtype=np.int64)
        difficult = 0
        for image_id in splits[name]:
            arr = read_labels(image_id)
            per_class += np.bincount(arr[:, 0].astype(int), minlength=len(CLASS_NAMES))
            difficult += len((voc / "difficult" / f"{image_id}.txt").read_text().splitlines())
        rows.append([name, len(splits[name]), int(per_class.sum()), difficult, *per_class.tolist()])
    out = paths.repo_root() / "results" / "data_counts.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    header = ["split", "images", "boxes", "difficult_boxes", *CLASS_NAMES]
    lines = [",".join(header)] + [",".join(str(v) for v in r) for r in rows]
    _write_if_changed(out, "\n".join(lines) + "\n")


def prepare(force: bool = False) -> None:
    """Download, unpack, convert and split VOC. Does nothing if all outputs exist."""
    voc = paths.voc_dir()
    splits_dir = paths.release_dir() / "splits"
    if not force and _is_prepared(voc, splits_dir):
        return

    archives = download()
    raw = voc / "raw"
    for path in archives.values():
        _unpack(path, raw)

    listed = _devkit_ids(raw)
    for key, expected in EXPECTED_COUNTS.items():
        if len(listed[key]) != expected:
            raise RuntimeError(
                f"{key}: found {len(listed[key])} images, expected {expected}. "
                "The expected count is fixed. Stop and report this."
            )
    pool = [_global(i, "2007") for i in listed["voc07_trainval"]] + [
        _global(i, "2012") for i in listed["voc12_trainval"]
    ]
    test = [_global(i, "2007") for i in listed["voc07_test"]]
    splits = compute_splits(pool, test)

    for sub in ("images", "labels_clean", "difficult"):
        (voc / sub).mkdir(exist_ok=True)
    devkit = raw / "VOCdevkit"
    for key, year in (("voc07_trainval", "2007"), ("voc12_trainval", "2012"), ("voc07_test", "2007")):
        for raw_id in listed[key]:
            gid = _global(raw_id, year)
            base = devkit / f"VOC{year}"
            _store_image(base / "JPEGImages" / f"{raw_id}.jpg", image_path(gid))
            kept, difficult = parse_annotation(base / "Annotations" / f"{raw_id}.xml")
            _write_if_changed(voc / "labels_clean" / f"{gid}.txt", _label_text(kept))
            _write_if_changed(voc / "difficult" / f"{gid}.txt", _label_text(difficult))

    write_splits(splits, splits_dir)
    _write_counts(splits, voc)
    _build_base_views(force)


def _build_base_views(force: bool) -> None:
    from nmu import views  # views imports this module, so import it late

    views.build_base_views(force)
