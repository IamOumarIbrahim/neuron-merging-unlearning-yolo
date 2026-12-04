"""Bad labels: forget, retain and control sets, and the class-pair (partner) map.

The rules are fixed by ``docs/STUDY_SPEC.md`` Section 7.2 and the M03 prompt.
Everything here is deterministic: the same inputs give byte-identical files.
"""

from __future__ import annotations

import json
from pathlib import Path

import networkx as nx
import numpy as np

from nmu import paths
from nmu.data import voc

N_CLASSES = len(voc.CLASS_NAMES)  # 20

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
