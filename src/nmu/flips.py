"""Bad labels: forget, retain and control sets, and the class-pair (partner) map.

The rules are fixed by ``docs/STUDY_SPEC.md`` Section 7.2 and the M03 prompt.
Everything here is deterministic: the same inputs give byte-identical files.
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import networkx as nx
import numpy as np
import pandas as pd

from nmu import paths, views
from nmu.data import voc

N_CLASSES = len(voc.CLASS_NAMES)  # 20
FLIP_TYPES = ("uniform", "confusion")
COLUMNS = ("image_id", "box_index", "cls_true", "cls_bad", "x", "y", "w", "h")
_DTYPES = {
    "image_id": "str",
    "box_index": "int64",
    "cls_true": "int64",
    "cls_bad": "int64",
    "x": "float64",
    "y": "float64",
    "w": "float64",
    "h": "float64",
}
COORD_DECIMALS = 6  # boxes in bad_labels.csv; the views always use the clean boxes
BOX_TOLERANCE = 1e-6

# The study sets (spec Section 7.2).
STUDY_RATES = (0.05, 0.10, 0.20)
STUDY_SEEDS = (0, 1, 2)
HEADLINE = ("confusion", 0.10)  # gets two extra seeds
HEADLINE_EXTRA_SEEDS = (3, 4)
CONTROL_SEEDS = (0, 1, 2, 3, 4)

# Random streams: numpy.random.default_rng([seed, stream]).
_SELECT, _UNIFORM, _CONTROL = 0, 1, 2

# ---------------------------------------------------------------------------
# Partner map (class-confusion flips)
# ---------------------------------------------------------------------------


def _confusion_block(confusion: np.ndarray) -> np.ndarray:
    """The 20 x 20 class block of a confusion matrix, as float64.

    A 21 x 21 matrix (Ultralytics adds a background row and column at the end)
    loses its last row and column.
    """
    c = np.asarray(confusion, dtype=np.float64)
    if c.shape == (N_CLASSES + 1, N_CLASSES + 1):
        c = c[:N_CLASSES, :N_CLASSES]
    if c.shape != (N_CLASSES, N_CLASSES):
        raise ValueError(
            f"Confusion matrix must be {N_CLASSES} x {N_CLASSES} "
            f"(or {N_CLASSES + 1} x {N_CLASSES + 1} with background), got {c.shape}."
        )
    if not np.isfinite(c).all():
        raise ValueError("Confusion matrix has NaN or infinite values.")
    if (c < 0).any():
        raise ValueError("Confusion matrix has negative counts.")
    return c


def _check_partner_map(partner_map: dict[int, int] | None) -> dict[int, int]:
    """Return the map with int keys, sorted. ValueError unless it is 10 disjoint swaps."""
    if partner_map is None:
        raise ValueError("Class-confusion flips need a partner_map (see load_partner_map).")
    try:
        m = {int(k): int(v) for k, v in partner_map.items()}
    except (TypeError, ValueError, AttributeError) as exc:
        raise ValueError(f"partner_map must map class index to class index: {exc}") from exc
    if sorted(m) != list(range(N_CLASSES)):
        raise ValueError(f"partner_map must have exactly the keys 0 to {N_CLASSES - 1}.")
    for c, p in m.items():
        if not 0 <= p < N_CLASSES:
            raise ValueError(f"partner_map[{c}] = {p} is not a class index.")
        if p == c:
            raise ValueError(f"partner_map maps class {c} to itself: that box would not change.")
        if m[p] != c:
            raise ValueError(f"partner_map is not a swap: {c} -> {p} but {p} -> {m[p]}.")
    return dict(sorted(m.items()))


def _pairs(partner_map: dict[int, int]) -> list[list[int]]:
    return sorted([c, p] for c, p in partner_map.items() if c < p)


def build_partner_map(confusion: np.ndarray) -> dict[int, int]:
    """10 disjoint class pairs with the largest total confusion, as a swap map.

    ``S = C + C.T`` with a zero diagonal is the weight of a complete graph on the
    20 classes. Edges are added in sorted ``(i, j)`` order, so ties always
    resolve the same way. ``networkx.max_weight_matching`` with
    ``maxcardinality=True`` gives a perfect matching (10 pairs) even when all
    counts are zero.
    """
    c = _confusion_block(confusion)
    s = c + c.T
    np.fill_diagonal(s, 0.0)
    whole = bool(np.all(s == np.round(s)))  # integer weights keep networkx exact
    graph = nx.Graph()
    graph.add_nodes_from(range(N_CLASSES))
    for i in range(N_CLASSES):
        for j in range(i + 1, N_CLASSES):
            graph.add_edge(i, j, weight=int(s[i, j]) if whole else float(s[i, j]))
    matching = nx.max_weight_matching(graph, maxcardinality=True)
    m: dict[int, int] = {}
    for a, b in matching:
        m[int(a)], m[int(b)] = int(b), int(a)
    if len(m) != N_CLASSES:
        raise RuntimeError(f"Matching covers {len(m)} classes, not {N_CLASSES}.")
    return _check_partner_map(m)


def load_partner_map(path: Path | None = None) -> dict[int, int]:
    """Read ``release/partner_map.json`` (or ``path``) and check it is 10 swaps."""
    path = Path(path) if path is not None else paths.release_dir() / "partner_map.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} does not exist. Build it from the clean model with "
            "scripts/build_partner_map.py."
        )
    data = json.loads(path.read_text())
    m = _check_partner_map({int(k): v for k, v in data["map"].items()})
    if [list(p) for p in data.get("pairs", [])] != _pairs(m):
        raise ValueError(f"{path}: 'pairs' does not match 'map'.")
    return m


def _write_if_changed(path: Path, data: bytes) -> bool:
    """Write ``data`` unless the file already holds exactly these bytes."""
    if path.is_file() and path.read_bytes() == data:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)
    return True


def _release_ref(path: Path) -> str:
    """Path as written into a release file: relative to the repository, else the name."""
    try:
        return path.resolve().relative_to(paths.repo_root().resolve()).as_posix()
    except ValueError:
        return path.name


def write_partner_map(
    confusion: np.ndarray,
    source_run: str,
    out_dir: Path | None = None,
    validation: dict | None = None,
) -> Path:
    """Write ``partner_confusion.csv`` and ``partner_map.json``; return the JSON path.

    The CSV holds the 20 x 20 counts that were used, in the Ultralytics layout:
    rows are the predicted class, columns the true class. ``validation`` (for
    example the confidence threshold) is stored in the JSON as it is.
    """
    c = _confusion_block(confusion)
    if not np.all(c == np.round(c)):
        raise ValueError("Confusion counts must be whole numbers.")
    m = build_partner_map(c)
    out_dir = Path(out_dir) if out_dir is not None else paths.release_dir()
    csv_path = out_dir / "partner_confusion.csv"
    lines = ["predicted," + ",".join(voc.CLASS_NAMES)]
    for name, row in zip(voc.CLASS_NAMES, c.astype(np.int64), strict=True):
        lines.append(name + "," + ",".join(str(int(v)) for v in row))
    _write_if_changed(csv_path, ("\n".join(lines) + "\n").encode())

    fields = {
        "pairs": _pairs(m),
        "map": {str(k): v for k, v in m.items()},
        "source_run": source_run,
        "confusion_csv": _release_ref(csv_path),
    }
    if validation is not None:
        fields["validation"] = validation
    body = ",\n".join(f"  {json.dumps(k)}: {json.dumps(v)}" for k, v in fields.items())
    json_path = out_dir / "partner_map.json"
    _write_if_changed(json_path, ("{\n" + body + "\n}\n").encode())
    return json_path


# ---------------------------------------------------------------------------
# Source: the split lists and clean labels that flips are drawn from
# ---------------------------------------------------------------------------


def _check_ids(name: str, ids) -> tuple[str, ...]:
    ids = tuple(str(i) for i in ids)
    if list(ids) != sorted(set(ids)):
        raise ValueError(f"The {name} IDs must be sorted and unique.")
    return ids


@dataclass(frozen=True, eq=False)
class Source:
    """Split lists and clean labels (read-only copies). ``voc_source()`` is the real one."""

    train: tuple[str, ...]
    val: tuple[str, ...]
    test: tuple[str, ...]
    labels: Mapping[str, np.ndarray]  # every training and validation image

    def __post_init__(self) -> None:
        train, val = _check_ids("train", self.train), _check_ids("val", self.val)
        test = tuple(str(i) for i in self.test)
        if set(train) & set(val) or set(test) & (set(train) | set(val)):
            raise ValueError("The train, val and test splits overlap.")
        labels = {}
        for image_id in train + val:
            if image_id not in self.labels:
                raise ValueError(f"No labels for {image_id}.")
            arr = np.array(self.labels[image_id], dtype=np.float32, copy=True)
            if arr.size == 0:
                arr = arr.reshape(0, 5)
            if arr.ndim != 2 or arr.shape[1] != 5:
                raise ValueError(f"{image_id}: labels must have shape (n, 5), got {arr.shape}.")
            cls = arr[:, 0]
            if not (np.all(cls == np.round(cls)) and np.all((cls >= 0) & (cls < N_CLASSES))):
                raise ValueError(f"{image_id}: class indices must be whole numbers 0 to 19.")
            arr.flags.writeable = False
            labels[image_id] = arr
        object.__setattr__(self, "train", train)
        object.__setattr__(self, "val", val)
        object.__setattr__(self, "test", test)
        object.__setattr__(self, "labels", MappingProxyType(labels))


@functools.cache
def voc_source() -> Source:
    """The real VOC splits (``release/splits/``) and clean labels (data disk). Cached."""
    train, val, test = (voc.split_ids(name) for name in ("train", "val", "test"))
    labels = {image_id: voc.read_labels(image_id) for image_id in (*train, *val)}
    return Source(tuple(train), tuple(val), tuple(test), labels)


def _source(source: Source | None) -> Source:
    return source if source is not None else voc_source()


# ---------------------------------------------------------------------------
# Arguments and names
# ---------------------------------------------------------------------------


def _check_type(flip_type: str) -> str:
    if flip_type not in FLIP_TYPES:
        raise ValueError(f"flip_type must be one of {FLIP_TYPES}, got {flip_type!r}.")
    return flip_type


def _check_seed(seed: int) -> int:
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise TypeError(f"seed must be an integer, got {seed!r}.")
    if seed < 0:
        raise ValueError(f"seed must be 0 or more, got {seed}.")
    return int(seed)


def _percent(rate: float) -> int:
    """The rate as a whole percent from 1 to 99. Anything else is an error."""
    if isinstance(rate, bool) or not isinstance(rate, (int, float, np.integer, np.floating)):
        raise TypeError(f"rate must be a number, got {rate!r}.")
    value = float(rate) * 100
    pct = round(value)
    if abs(value - pct) > 1e-9 or not 1 <= pct <= 99:
        raise ValueError(f"rate must be a whole percent from 0.01 to 0.99, got {rate!r}.")
    return pct


def flip_id(flip_type: str, rate: float, seed: int) -> str:
    """``<type>_r<rate %, 2 digits>_s<seed>``; ``control_<type>_s<seed>`` when rate is 1.0."""
    _check_type(flip_type)
    seed = _check_seed(seed)
    if rate == 1.0:
        return f"control_{flip_type}_s{seed}"
    return f"{flip_type}_r{_percent(rate):02d}_s{seed}"


def retain_id(rate: float, seed: int) -> str:
    """Name of a retain set and of its view: ``retain_r<rate>_s<seed>``."""
    return f"retain_r{_percent(rate):02d}_s{_check_seed(seed)}"


_SEED = r"(0|[1-9][0-9]*)"
_FLIP_RE = re.compile(rf"(uniform|confusion)_r([0-9]{{2}})_s{_SEED}")
_CONTROL_RE = re.compile(rf"control_(uniform|confusion)_s{_SEED}")


def parse_flip_id(name: str) -> tuple[str, float, int]:
    """Inverse of ``flip_id``: (flip_type, rate, seed). Rate 1.0 means a control set."""
    if m := _FLIP_RE.fullmatch(name):
        pct = int(m[2])
        if pct >= 1:
            return m[1], pct / 100, int(m[3])
    if m := _CONTROL_RE.fullmatch(name):
        return m[1], 1.0, int(m[2])
    raise ValueError(
        f"{name!r} is not a flip-set ID such as uniform_r05_s0, confusion_r10_s3 "
        "or control_uniform_s0."
    )


def study_flip_ids() -> list[str]:
    """The 20 flip sets of the study, uniform first."""
    ids = [flip_id(t, r, s) for t in FLIP_TYPES for r in STUDY_RATES for s in STUDY_SEEDS]
    return ids + [flip_id(*HEADLINE, s) for s in HEADLINE_EXTRA_SEEDS]


def study_retain() -> list[tuple[float, int]]:
    """Every (rate, seed) that a study flip set uses."""
    return [(r, s) for r in STUDY_RATES for s in STUDY_SEEDS] + [
        (HEADLINE[1], s) for s in HEADLINE_EXTRA_SEEDS
    ]


def study_controls() -> list[tuple[str, int]]:
    return [(t, s) for t in FLIP_TYPES for s in CONTROL_SEEDS]


# ---------------------------------------------------------------------------
# Flip sets
# ---------------------------------------------------------------------------


def _frame(data) -> pd.DataFrame:
    """The bad-label table with fixed columns, dtypes and a plain 0..n-1 index."""
    df = pd.DataFrame(data, columns=list(COLUMNS))
    return df.astype(_DTYPES).reset_index(drop=True)


@dataclass(frozen=True, eq=False)
class FlipSet:
    """One forget set (or control set) with its bad labels.

    ``rate`` is 1.0 for a control set; then ``forget_ids`` holds its image IDs.
    ``bad_labels`` has one row per box of every image in ``forget_ids``, sorted
    by ``image_id, box_index``. A box never keeps its true class.
    """

    flip_type: str
    rate: float
    seed: int
    forget_ids: tuple[str, ...]
    bad_labels: pd.DataFrame

    def __post_init__(self) -> None:
        _check_type(self.flip_type)
        seed = _check_seed(self.seed)
        rate = 1.0 if self.rate == 1.0 else _percent(self.rate) / 100
        ids = tuple(self.forget_ids)
        if list(ids) != sorted(set(ids)):
            raise ValueError("forget_ids must be sorted and unique.")
        if list(self.bad_labels.columns) != list(COLUMNS):
            raise ValueError(f"bad_labels must have the columns {COLUMNS}.")
        df = _frame(self.bad_labels)  # own copy, fixed dtypes
        same = df["cls_bad"] == df["cls_true"]
        if same.any():
            row = df[same].iloc[0]
            raise ValueError(
                f"{row.image_id} box {row.box_index} keeps its class {row.cls_true}: "
                "every box of a forget image must change class."
            )
        for col in ("cls_true", "cls_bad"):
            if not df[col].between(0, N_CLASSES - 1).all():
                raise ValueError(f"{col} must be a class index 0 to {N_CLASSES - 1}.")
        keys = list(zip(df["image_id"], df["box_index"], strict=True))
        if keys != sorted(set(keys)):
            raise ValueError("bad_labels must be sorted by image_id, box_index, without repeats.")
        if not (df.groupby("image_id", sort=False).cumcount() == df["box_index"]).all():
            raise ValueError("box_index must count 0, 1, 2, ... inside each image.")
        if tuple(df["image_id"].unique()) != ids:
            raise ValueError("bad_labels must cover exactly the images in forget_ids.")
        object.__setattr__(self, "seed", seed)
        object.__setattr__(self, "rate", rate)
        object.__setattr__(self, "forget_ids", ids)
        object.__setattr__(self, "bad_labels", df)

    @property
    def is_control(self) -> bool:
        return self.rate == 1.0

    @property
    def flip_id(self) -> str:
        return flip_id(self.flip_type, self.rate, self.seed)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, FlipSet):
            return NotImplemented
        mine = (self.flip_type, self.rate, self.seed, self.forget_ids)
        theirs = (other.flip_type, other.rate, other.seed, other.forget_ids)
        return (
            mine == theirs
            and self.bad_labels.dtypes.equals(other.bad_labels.dtypes)
            and self.bad_labels.equals(other.bad_labels)
        )

    __hash__ = None  # mutable table inside


def n_forget(rate: float, n_train: int) -> int:
    """``floor(rate * n_train + 0.5)``, computed exactly with the whole percent."""
    return (_percent(rate) * int(n_train) + 50) // 100


def _eligible(ids, labels: Mapping[str, np.ndarray]) -> list[str]:
    """Images with at least one (non-difficult) box, sorted."""
    return sorted(i for i in ids if len(labels[i]) > 0)


def select_forget(rate: float, seed: int, *, source: Source | None = None) -> tuple[str, ...]:
    """The forget images for (rate, seed). Never depends on the flip type.

    ``perm = default_rng([seed, 0]).permutation(sorted eligible IDs)``; the
    forget set is the first ``n_forget`` IDs of ``perm``, sorted. One seed gives
    nested sets: 5% inside 10% inside 20%.
    """
    src = _source(source)
    seed = _check_seed(seed)
    n_f = n_forget(rate, len(src.train))
    eligible = _eligible(src.train, src.labels)
    if n_f < 1:
        raise ValueError(f"rate {rate} of {len(src.train)} images is an empty forget set.")
    if n_f > len(eligible):
        raise ValueError(
            f"The forget set needs {n_f} images, but only {len(eligible)} training images "
            "are eligible (have at least one box)."
        )
    perm = np.random.default_rng([seed, _SELECT]).permutation(np.array(eligible))
    return tuple(sorted(perm[:n_f].tolist()))


def retain_ids(rate: float, seed: int, *, source: Source | None = None) -> list[str]:
    """Training split minus the forget set, sorted. Depends only on rate and seed."""
    src = _source(source)
    forget = set(select_forget(rate, seed, source=src))
    return sorted(i for i in src.train if i not in forget)


def _coord(value: float) -> float:
    """A box coordinate as stored in ``bad_labels.csv`` (6 decimals), so files round-trip."""
    return float(f"{float(value):.{COORD_DECIMALS}f}")


def _flip_table(
    ids: tuple[str, ...],
    labels: Mapping[str, np.ndarray],
    flip_type: str,
    seed: int,
    stream: int,
    partner_map: dict[int, int] | None,
) -> pd.DataFrame:
    """Bad label of every box: images in sorted order, boxes in file order."""
    rng = np.random.default_rng([seed, stream]) if flip_type == "uniform" else None
    cols: dict[str, list] = {c: [] for c in COLUMNS}
    for image_id in ids:
        arr = labels[image_id]
        for box, row in enumerate(arr):
            true = int(row[0])
            if rng is not None:
                k = int(rng.integers(0, N_CLASSES - 1))  # one of the 19 other classes
                bad = k if k < true else k + 1
            else:
                bad = partner_map[true]
            cols["image_id"].append(image_id)
            cols["box_index"].append(box)
            cols["cls_true"].append(true)
            cols["cls_bad"].append(bad)
            for name, value in zip("xywh", row[1:], strict=True):
                cols[name].append(_coord(value))
    return _frame(cols)


def make_flipset(
    flip_type: str,
    rate: float,
    seed: int,
    partner_map: dict[int, int] | None = None,
    *,
    source: Source | None = None,
) -> FlipSet:
    """The forget set for (rate, seed) with every box flipped by ``flip_type``.

    Uniform: ``default_rng([seed, 1])``, one draw ``k = integers(0, 19)`` per box,
    bad class ``k if k < true else k + 1``. Class-confusion: bad class
    ``partner_map[true]``; the map is required.
    """
    _check_type(flip_type)
    seed = _check_seed(seed)
    pm = _check_partner_map(partner_map) if flip_type == "confusion" else None
    src = _source(source)
    ids = select_forget(rate, seed, source=src)
    table = _flip_table(ids, src.labels, flip_type, seed, _UNIFORM, pm)
    return FlipSet(flip_type, _percent(rate) / 100, seed, ids, table)


def make_control(
    flip_type: str,
    seed: int,
    partner_map: dict[int, int] | None = None,
    *,
    source: Source | None = None,
) -> FlipSet:
    """All eligible validation images, every box flipped by the same rule.

    Uniform uses ``default_rng([seed, 2])``. Never used for training.
    """
    _check_type(flip_type)
    seed = _check_seed(seed)
    pm = _check_partner_map(partner_map) if flip_type == "confusion" else None
    src = _source(source)
    ids = tuple(_eligible(src.val, src.labels))
    table = _flip_table(ids, src.labels, flip_type, seed, _CONTROL, pm)
    return FlipSet(flip_type, 1.0, seed, ids, table)


def flip_labels(fs: FlipSet, *, source: Source | None = None) -> dict[str, np.ndarray]:
    """Full label array of every image in ``fs``, with the bad classes in place.

    Boxes are the clean boxes, exactly. Raises ValueError if ``fs`` does not
    match the clean labels (wrong split, other box count, other true class, or
    a box that moved by more than 1e-6).
    """
    src = _source(source)
    split_name = "validation" if fs.is_control else "training"
    split = set(src.val if fs.is_control else src.train)
    df = fs.bad_labels
    if df.empty:
        return {}
    image_ids = df["image_id"].to_numpy()
    starts = np.flatnonzero(np.r_[True, image_ids[1:] != image_ids[:-1]])  # first row of each image
    ends = np.r_[starts[1:], len(df)]
    cls_true = df["cls_true"].to_numpy()
    cls_bad = df["cls_bad"].to_numpy()
    boxes = df[["x", "y", "w", "h"]].to_numpy()
    out: dict[str, np.ndarray] = {}
    for image_id, a, b in zip(fs.forget_ids, starts, ends, strict=True):
        if image_id not in split:
            raise ValueError(f"{fs.flip_id}: {image_id} is not in the {split_name} split.")
        clean = src.labels[image_id]
        problem = None
        if len(clean) != b - a:
            problem = f"{b - a} rows but {len(clean)} clean boxes"
        elif not np.array_equal(cls_true[a:b], clean[:, 0].astype(np.int64)):
            problem = "cls_true differs from the clean class"
        elif np.abs(boxes[a:b] - clean[:, 1:]).max() > BOX_TOLERANCE:
            problem = "a box differs from the clean box"
        if problem:
            raise ValueError(f"{fs.flip_id}: {image_id}: {problem}. Rebuild the flip set.")
        arr = clean.copy()  # writeable copy, float32, clean boxes
        arr[:, 0] = cls_bad[a:b]
        out[image_id] = arr
    return out


# ---------------------------------------------------------------------------
# Release files (release/flips/)
# ---------------------------------------------------------------------------

_SUMS = "SHA256SUMS"
_RETAIN_RE = re.compile(rf"retain_r([0-9]{{2}})_s{_SEED}")


def flips_dir() -> Path:
    return paths.release_dir() / "flips"


def parse_retain_id(name: str) -> tuple[float, int]:
    """Inverse of ``retain_id``: (rate, seed)."""
    m = _RETAIN_RE.fullmatch(name)
    if not m or int(m[1]) < 1:
        raise ValueError(f"{name!r} is not a retain-set ID such as retain_r05_s0.")
    return int(m[1]) / 100, int(m[2])


def _ids_bytes(ids) -> bytes:
    return "".join(f"{i}\n" for i in ids).encode()


def _csv_bytes(df: pd.DataFrame) -> bytes:
    text = df.to_csv(index=False, float_format=f"%.{COORD_DECIMALS}f", lineterminator="\n")
    return text.encode()


def _ids_name(fs_is_control: bool) -> str:
    return "image_ids.txt" if fs_is_control else "forget_ids.txt"


def write_release(fs: FlipSet, out_dir: Path | None = None) -> Path:
    """Write ``forget_ids.txt`` (``image_ids.txt`` for a control set) and ``bad_labels.csv``.

    Default folder: ``release/flips/<flip_id>/``. A file that already holds the
    same bytes is not touched. Returns the folder.
    """
    out = Path(out_dir) if out_dir is not None else flips_dir() / fs.flip_id
    _write_if_changed(out / _ids_name(fs.is_control), _ids_bytes(fs.forget_ids))
    _write_if_changed(out / "bad_labels.csv", _csv_bytes(fs.bad_labels))
    return out


def write_retain(
    rate: float, seed: int, out_dir: Path | None = None, *, source: Source | None = None
) -> Path:
    """Write ``retain_r<rate>_s<seed>.txt`` (sorted IDs) into ``release/flips/``."""
    out = (Path(out_dir) if out_dir is not None else flips_dir()) / f"{retain_id(rate, seed)}.txt"
    _write_if_changed(out, _ids_bytes(retain_ids(rate, seed, source=source)))
    return out


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_checksums(folder: Path | None = None, root: Path | None = None) -> Path:
    """``SHA256SUMS`` of every file under ``folder`` (default ``release/flips/``).

    ``sha256sum`` format, paths relative to ``root`` (default: the repository),
    sorted, so ``sha256sum -c release/flips/SHA256SUMS`` works from the root.
    """
    folder = Path(folder) if folder is not None else flips_dir()
    root = Path(root) if root is not None else paths.repo_root()
    files = [
        p for p in folder.rglob("*") if p.is_file() and p.name != _SUMS and p.suffix != ".tmp"
    ]
    rel = sorted((p.relative_to(root).as_posix(), p) for p in files)
    text = "".join(f"{_sha256(p)}  {name}\n" for name, p in rel)
    sums = folder / _SUMS
    _write_if_changed(sums, text.encode())
    return sums


def _check_sums(folder: Path, files: list[Path]) -> None:
    """If ``SHA256SUMS`` next to ``folder`` lists these files, their bytes must match it."""
    sums = folder.parent / _SUMS
    if not sums.is_file():
        return
    listed = {}
    for line in sums.read_text().splitlines():
        digest, _, name = line.partition("  ")
        listed[tuple(name.split("/")[-2:])] = digest
    for f in files:
        want = listed.get((folder.name, f.name))
        if want is not None and want != _sha256(f):
            raise ValueError(
                f"{f} differs from {sums}. The release was changed by hand or not "
                "rebuilt. Run scripts/make_flips.py again."
            )


def load_flipset(flip_id: str | os.PathLike) -> FlipSet:
    """Read a flip set from ``release/flips/<flip_id>/`` (or from a folder path).

    A folder must be named after its flip ID. Files listed in
    ``release/flips/SHA256SUMS`` must match their checksum.
    """
    if isinstance(flip_id, os.PathLike) or "/" in flip_id:
        folder = Path(flip_id)
    else:
        folder = flips_dir() / flip_id
    flip_type, rate, seed = parse_flip_id(folder.name)
    ids_path = folder / _ids_name(rate == 1.0)
    csv_path = folder / "bad_labels.csv"
    if not ids_path.is_file() or not csv_path.is_file():
        raise FileNotFoundError(
            f"No release files for {folder.name} in {folder}. "
            f"Run: pixi run python scripts/make_flips.py --flip-id {folder.name}"
        )
    _check_sums(folder, [ids_path, csv_path])
    ids = tuple(ids_path.read_text().split())
    raw = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    if tuple(raw.columns) != COLUMNS:
        raise ValueError(f"{csv_path} must have the columns {COLUMNS}.")
    # Python's int() and float() parse exactly, so the file round-trips bit for bit.
    cols = {"image_id": raw["image_id"].tolist()}
    for c in COLUMNS[1:]:
        cast = int if _DTYPES[c] == "int64" else float
        cols[c] = [cast(v) for v in raw[c]]
    return FlipSet(flip_type, rate, seed, ids, _frame(cols))


# ---------------------------------------------------------------------------
# Views (data disk)
# ---------------------------------------------------------------------------


def build_views(fs: FlipSet) -> dict[str, bool]:
    """Build the views of a flip set, or keep them when they are already right.

    Flip set: ``<flip_id>`` (training split, bad labels on the forget images,
    validation view ``val``), ``forget_bad_<flip_id>`` and
    ``forget_true_<flip_id>`` (forget images; each is its own validation view).
    Control set: ``control_<type>_s<seed>``. Returns {view ID: rebuilt}.
    """
    src = voc_source()
    bad = flip_labels(fs, source=src)
    ids = list(fs.forget_ids)
    if fs.is_control:
        return {fs.flip_id: views.ensure_view(fs.flip_id, ids, bad, val_view=fs.flip_id)[1]}
    full = {image_id: src.labels[image_id] for image_id in src.train}
    full.update(bad)
    out = {fs.flip_id: views.ensure_view(fs.flip_id, list(src.train), full, val_view="val")[1]}
    for prefix, labels in (("forget_bad_", bad), ("forget_true_", None)):
        name = prefix + fs.flip_id
        out[name] = views.ensure_view(name, ids, labels, val_view=name)[1]
    return out


def build_retain_view(rate: float, seed: int) -> bool:
    """View ``retain_r<rate>_s<seed>``: the retain set, clean labels. Returns rebuilt."""
    name = retain_id(rate, seed)
    return views.ensure_view(name, retain_ids(rate, seed), None, val_view="val")[1]
