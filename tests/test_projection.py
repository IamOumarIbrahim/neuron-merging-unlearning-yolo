"""M06b Task 3: the projection report for H3.3 and its script."""

from __future__ import annotations

import importlib.util
import math
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from compress_helpers import coco_model
from nmu.compress import analysis
from nmu.compress.convert import to_split_free
from nmu.compress.groups import build_groups, keep_count


def test_removed_share_math():
    labels = np.array([0, 0, 1, 1, 1])
    const = np.array([[1.0, 2.0], [1.0, 2.0], [3.0, 0.0], [3.0, 0.0], [3.0, 0.0]])
    assert analysis.removed_share(const, labels)[1] == pytest.approx(0.0, abs=1e-12)
    zero_mean = np.array([[1.0, 2.0], [-1.0, -2.0], [3.0, 0.0], [-1.0, 1.0], [-2.0, -1.0]])
    assert analysis.removed_share(zero_mean, labels)[1] == pytest.approx(1.0, abs=1e-12)
    norm2, share = analysis.removed_share(np.zeros((5, 2)), labels)
    assert norm2 == 0.0 and math.isnan(share)


def _pair(kind: str):
    """A split-free model, a copy whose folded rows differ by a chosen Delta, and labels."""
    ref = to_split_free(coco_model("yolov8n")).double()
    new = deepcopy(ref)
    rng = np.random.default_rng(0)
    labels = {}
    with torch.no_grad():
        for g in build_groups(new):
            k = keep_count(g.n, 0.3)
            if g.n <= 8 or k >= g.n:
                continue
            lab = np.arange(g.n) % k
            labels[g.gid] = lab
            for conv_name in g.conv_producers():
                conv = new.get_submodule(conv_name)
                bn = new.get_submodule(g.bn_of(conv_name))
                rows = [r[0] for r in g.producer_map(conv_name)]
                d = int(np.prod(conv.weight.shape[1:]))
                if kind == "constant":
                    delta = rng.normal(size=(k, d))[lab]
                else:
                    delta = rng.normal(size=(g.n, d))
                    for c in range(k):
                        delta[lab == c] -= delta[lab == c].mean(0)
                s = (bn.weight / torch.sqrt(bn.running_var + bn.eps))[rows]
                dw = torch.from_numpy(delta * 1e-3) / s[:, None]  # folded a = s W
                conv.weight[rows] += dw.reshape(len(rows), *conv.weight.shape[1:])
    return ref, new, labels


def _check_delta(kind: str, want: float, monkeypatch) -> None:
    ref, new, labels = _pair(kind)
    monkeypatch.setattr(analysis, "fold_clusters", lambda model, p, seed=0, repair="none": labels)
    df = analysis.projection_report(ref, new, 0.3)
    assert list(df.columns) == analysis.COLUMNS
    merged = df[df["gid"].isin(list(labels))]
    assert len(merged) > 50
    assert (merged["delta_norm2"] > 0).all()
    assert np.allclose(merged["removed_share"], want, atol=1e-9)
    assert (merged["ari"] == 1.0).all()
    # Skipped groups keep every channel: nothing is removed.
    rest = df[~df["gid"].isin(list(labels))]
    assert ((rest["k"] == rest["n"]) & (rest["removed_share"].abs() < 1e-12)).all()


def test_projection_constant_delta(monkeypatch):
    _check_delta("constant", 0.0, monkeypatch)


def test_projection_zero_mean_delta(monkeypatch):
    _check_delta("zero_mean", 1.0, monkeypatch)


def test_projection_identical_models():
    model = coco_model("yolo11n")
    df = analysis.projection_report(model, deepcopy(model), 0.3, seed=0)
    assert len(df) > 60
    assert (df["delta_norm2"] == 0.0).all()
    assert df["removed_share"].isna().all()
    assert (df["ari"] == 1.0).all()
    assert set(df["region"]) == {"backbone", "neck", "head"}
    merged = df[df["k"] < df["n"]]
    assert (merged["k"] == [keep_count(n, 0.3) for n in merged["n"]]).all()


def test_fold_clusters_match_compress():
    from nmu.compress import compress

    model = coco_model("yolov8n")
    labels = analysis.fold_clusters(model, 0.3, seed=0)
    _, report = compress(model, "fold", 0.3, "none", seed=0)
    for e in report["groups"]:
        if e["skipped"]:
            assert e["gid"] not in labels
            continue
        sizes = np.bincount(labels[e["gid"]])
        assert len(sizes) == e["k"]
        hist = {}
        for s in sizes:
            hist[str(s)] = hist.get(str(s), 0) + 1
        assert hist == e["cluster_sizes"]


def test_projection_script(tmp_path):
    path = Path(__file__).resolve().parents[1] / "scripts" / "projection_report.py"
    spec = importlib.util.spec_from_file_location("projection_script", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    model = coco_model("yolov8n")
    ref, new = tmp_path / "ref.pt", tmp_path / "new.pt"
    torch.save({"model": model, "train_args": {}}, ref)
    changed = deepcopy(model)
    with torch.no_grad():
        changed.model[22].cv2[0][0].conv.weight.mul_(1.01)
    torch.save({"model": changed, "train_args": {}}, new)
    out = tmp_path / "proj.csv"
    assert mod.main(["--ref", str(ref), "--new", str(new), "--p", "0.3", "--out", str(out)]) == 0
    df = pd.read_csv(out)
    assert list(df.columns) == analysis.COLUMNS
    assert (df["delta_norm2"] > 0).sum() == 1
