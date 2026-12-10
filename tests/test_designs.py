"""M06b Task 3: group-size designs G1 and G2, and the end-to-end check of every method."""

from __future__ import annotations

import math

import numpy as np
import pytest

from compress_helpers import MODELS, coco_model, smoke_model, state_equal
from nmu.compress import compress, designs


def _X(n: int, seed: int = 0, d: int = 12) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=(n, d))


def test_g1_sizes():
    k, reason = designs.keep_for({"type": "G1", "g": 5}, 64, 0.3)
    assert (k, reason) == (13, None)
    labels = designs.balanced_kmeans(_X(64), k, seed=0)
    sizes = np.bincount(labels, minlength=k)
    assert len(sizes) == 13 and set(sizes.tolist()) <= {4, 5} and sizes.sum() == 64
    assert designs.keep_for({"type": "G1", "g": 50}, 16, 0.0) == (8, None)
    sizes = np.bincount(designs.balanced_kmeans(_X(16), 8, seed=0), minlength=8)
    assert sizes.tolist() == [2] * 8
    # p is ignored.
    assert designs.keep_for({"type": "G1", "g": 5}, 64, 0.9)[0] == 13


def test_g1_beats_random_assignment():
    # Well separated blobs of 4: balanced k-means finds them.
    rng = np.random.default_rng(3)
    centers = rng.normal(scale=20.0, size=(8, 6))
    X = np.repeat(centers, 4, axis=0) + rng.normal(scale=0.1, size=(32, 6))
    labels = designs.balanced_kmeans(X, 8, seed=0)
    for c in range(8):
        assert len(set(labels[4 * c : 4 * c + 4].tolist())) == 1


def test_g2_counts():
    n, p, g = 64, 0.3, 5
    assert designs.g2_count(n, p, g) == math.floor(19.2 / 4) == 4
    k, reason = designs.keep_for({"type": "G2", "g": g}, n, p)
    assert (k, reason) == (64 - 4 * 4, None)
    groups = designs.greedy_groups(_X(n), g, 4)
    assert len(groups) == 4 and all(len(m) == g for m in groups)
    flat = [i for m in groups for i in m]
    assert len(set(flat)) == 20  # disjoint; the other 44 channels are untouched
    assert designs.keep_for({"type": "G2", "g": 50}, n, p) == (n, "infeasible")
    # The groups must fit and leave the width floor.
    assert designs.g2_count(64, 0.9, 2) == 32
    assert designs.g2_count(16, 0.7, 2) == 8


def test_g2_greedy_picks_tightest():
    X = np.zeros((10, 2))
    X[:, 0] = [0, 10, 10.1, 10.2, 30, 50, 70, 90, 110, 130]
    assert designs.greedy_groups(X, 3, 1) == [[1, 2, 3]]


def test_g2_in_compress():
    model = coco_model("yolov8n")
    _, report = compress(model, "fold", 0.3, "ar", group_design={"type": "G2", "g": 5})
    done = [e for e in report["groups"] if not e["skipped"]]
    assert done
    for e in done:
        m = designs.g2_count(e["n"], 0.3, 5)
        assert e["k"] == e["n"] - 4 * m
        assert e["cluster_sizes"] == {"1": e["n"] - 5 * m, "5": m}
        assert e["removed_share"] == pytest.approx(4 * m / e["n"])
    _, r50 = compress(model, "fold", 0.3, "ar", group_design={"type": "G2", "g": 50})
    assert any(e["reason"] == "infeasible" for e in r50["groups"])


def test_g1_in_compress():
    _, report = compress(coco_model("yolo11n"), "fold", 0.0, "ar",
                           group_design={"type": "G1", "g": 5})  # fmt: skip
    for e in report["groups"]:
        if e["skipped"]:
            continue
        k = max(8, math.ceil(e["n"] / 5))
        q = e["n"] // k
        assert e["k"] == k
        assert set(e["cluster_sizes"]) <= {str(q), str(q + 1)}


def test_designs_deterministic():
    X = _X(64, seed=7)
    assert np.array_equal(designs.balanced_kmeans(X, 13, 1), designs.balanced_kmeans(X, 13, 1))
    assert designs.greedy_groups(X, 5, 4) == designs.greedy_groups(X, 5, 4)
    model = coco_model("yolov8n")
    for design in ({"type": "G1", "g": 5}, {"type": "G2", "g": 2}):
        a, _ = compress(model, "fold", 0.3, "ar", group_design=design, seed=3)
        b, _ = compress(model, "fold", 0.3, "ar", group_design=design, seed=3)
        assert state_equal(a, b)


def test_design_parse():
    assert designs.parse("G1:5") == {"type": "G1", "g": 5}
    assert designs.parse("g2:20") == {"type": "G2", "g": 20}
    for bad in ("G3:5", "G1", "G1:1", "G2:x"):
        with pytest.raises(ValueError):
            designs.parse(bad)


# ---------------------------------------------------------------------------
# End to end
# ---------------------------------------------------------------------------

CONFIGS = [
    ("fold", "ar", None),
    ("fold", "calib", None),
    ("nm_silu", "none", None),
    ("nm_vanilla", "none", None),
    ("fold", "ar", {"type": "G1", "g": 2}),
    ("fold", "ar", {"type": "G2", "g": 5}),
]


@pytest.mark.slow
@pytest.mark.gpu
@pytest.mark.parametrize("name", MODELS)
def test_end_to_end(name, tmp_path, monkeypatch):
    from ultralytics import YOLO

    import nmu.eval as ne
    from nmu import paths
    from nmu.compress import save_model
    from nmu.compress.repair import calib_ids

    for view in ("smoke32", "smoke64"):
        if not (paths.views_dir() / f"{view}.yaml").is_file():
            pytest.skip(f"View {view} missing: pixi run python scripts/train.py --smoke")
    monkeypatch.setattr(ne, "_view", lambda view_id, limit: "smoke32")
    model = smoke_model(name)
    ids = calib_ids("smoke64")
    for method, repair, design in CONFIGS:
        net, report = compress(model, method, 0.3, repair, calib_ids=ids, group_design=design,
                               calib_batch=8)  # fmt: skip
        assert report["params_after"] < report["params_before"], (method, design)
        metrics = ne.evaluate(net, None, parts=("test",), batch=8)
        assert math.isfinite(metrics["test_map"]), (method, repair, design)
        path = tmp_path / f"{method}-{repair}-{design['type'] if design else 'k'}.pt"
        save_model(net, path, report)
        loaded = YOLO(path).model
        assert sum(p.numel() for p in loaded.parameters()) == report["params_after"]
        print(f"{name} {method} {repair} {design}: test_map {metrics['test_map']:.4f}")


def test_script_new_options(tmp_path):
    import importlib.util
    import json
    from pathlib import Path

    from compress_helpers import smoke_path

    path = Path(__file__).resolve().parents[1] / "scripts" / "compress.py"
    spec = importlib.util.spec_from_file_location("compress_script", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    src = smoke_path("yolov8n")
    out = tmp_path / "g1.pt"
    args = ["--model", str(src), "--method", "fold", "--p", "0", "--repair", "ar",
            "--design", "G1:5", "--out", str(out)]  # fmt: skip
    assert mod.main(args) == 0
    report = json.loads(out.with_name("g1.pt.json").read_text())
    assert report["group_design"] == {"type": "G1", "g": 5} and report["removed_share"] > 0.5
    out = tmp_path / "nm.pt"
    args = ["--model", str(src), "--method", "nm_vanilla", "--p", "0.3", "--repair", "none",
            "--t", "0.3", "--out", str(out)]  # fmt: skip
    assert mod.main(args) == 0
    assert json.loads(out.with_name("nm.pt.json").read_text())["t"] == 0.3
