"""Release files (``release/flips/``) and the dataset views of the flip sets.

Release tests run on a synthetic source (fast) and on real VOC (slow). View
tests need the data disk (slow). The partner-map script test also needs the GPU.
"""

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from nmu import flips, paths, views
from nmu.data import voc
from synthetic import PM, SYNTH

ROOT = paths.repo_root()


@pytest.fixture(scope="module", params=["synthetic", pytest.param("voc", marks=pytest.mark.slow)])
def source(request):
    return SYNTH if request.param == "synthetic" else flips.voc_source()


def _sets(source):
    return (
        flips.make_flipset("uniform", 0.05, 0, source=source),
        flips.make_flipset("confusion", 0.10, 3, PM, source=source),
        flips.make_control("uniform", 1, source=source),
    )


def _digests(folder: Path) -> dict[str, str]:
    return {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.iterdir())
    }


# ------------------------------------------------------------------ release files


def test_release_roundtrip(source, tmp_path):
    for fs in _sets(source):
        out = flips.write_release(fs, tmp_path / fs.flip_id)
        assert out == tmp_path / fs.flip_id
        back = flips.load_flipset(out)
        pd.testing.assert_frame_equal(back.bad_labels, fs.bad_labels)
        assert back == fs
        assert back.flip_id == fs.flip_id


def test_release_bytes_stable(source, tmp_path):
    for fs in _sets(source):
        a = flips.write_release(fs, tmp_path / "a" / fs.flip_id)
        b = flips.write_release(fs, tmp_path / "b" / fs.flip_id)
        first = _digests(a)
        assert first == _digests(b)
        mtimes = {p.name: p.stat().st_mtime_ns for p in a.iterdir()}
        flips.write_release(fs, a)  # second write of the same set: no file touched
        assert _digests(a) == first
        assert {p.name: p.stat().st_mtime_ns for p in a.iterdir()} == mtimes


def test_release_format(tmp_path):
    fs, _, ctrl = _sets(SYNTH)
    out = flips.write_release(fs, tmp_path / fs.flip_id)
    assert sorted(p.name for p in out.iterdir()) == ["bad_labels.csv", "forget_ids.txt"]
    ids = (out / "forget_ids.txt").read_text()
    assert ids.endswith("\n") and ids.split("\n")[:-1] == list(fs.forget_ids)
    lines = (out / "bad_labels.csv").read_text().split("\n")
    assert lines[0] == "image_id,box_index,cls_true,cls_bad,x,y,w,h"
    assert lines[-1] == ""
    row = re.compile(r"[a-z0-9_]+,\d+,\d+,\d+(,[01]\.\d{6}){4}")
    assert all(row.fullmatch(line) for line in lines[1:-1])
    assert len(lines) - 2 == len(fs.bad_labels)
    cout = flips.write_release(ctrl, tmp_path / ctrl.flip_id)
    assert sorted(p.name for p in cout.iterdir()) == ["bad_labels.csv", "image_ids.txt"]


def test_load_by_id_and_checksums(tmp_path, monkeypatch):
    release = tmp_path / "release"
    monkeypatch.setattr(paths, "release_dir", lambda: release)
    fs, cf, ctrl = _sets(SYNTH)
    for s in (fs, cf, ctrl):
        flips.write_release(s)
    retain = flips.write_retain(0.05, 0, source=SYNTH)
    assert retain == release / "flips" / "retain_r05_s0.txt"
    assert retain.read_text().split() == flips.retain_ids(0.05, 0, source=SYNTH)
    sums = flips.write_checksums(root=tmp_path)
    assert sums == release / "flips" / "SHA256SUMS"
    listed = [line.split("  ", 1)[1] for line in sums.read_text().splitlines()]
    assert listed == sorted(listed)
    assert "release/flips/uniform_r05_s0/bad_labels.csv" in listed
    assert "release/flips/retain_r05_s0.txt" in listed and len(listed) == 7
    check = subprocess.run(["sha256sum", "--quiet", "-c", str(sums)], cwd=tmp_path, check=False)
    assert check.returncode == 0

    assert flips.load_flipset("uniform_r05_s0") == fs
    assert flips.load_flipset("control_uniform_s1") == ctrl
    with pytest.raises(FileNotFoundError, match="make_flips.py"):
        flips.load_flipset("uniform_r20_s0")

    csv = release / "flips" / "confusion_r10_s3" / "bad_labels.csv"
    text = csv.read_text()
    first = text.split("\n")[1].split(",")
    first[3] = str((int(first[3]) + 1) % 20)  # someone edits one bad class by hand
    csv.write_text(text.replace(text.split("\n")[1], ",".join(first), 1))
    with pytest.raises(ValueError, match="SHA256SUMS"):
        flips.load_flipset("confusion_r10_s3")


def test_load_rejects_bad_folder_name(tmp_path):
    fs = _sets(SYNTH)[0]
    out = flips.write_release(fs, tmp_path / "something_else")
    with pytest.raises(ValueError, match="flip-set ID"):
        flips.load_flipset(out)


def test_parse_retain_id():
    assert flips.parse_retain_id("retain_r05_s0") == (0.05, 0)
    assert flips.parse_retain_id("retain_r10_s4") == (0.10, 4)
    assert flips.retain_id(0.20, 2) == "retain_r20_s2"
    with pytest.raises(ValueError):
        flips.parse_retain_id("retain_r5_s0")


def test_release_docs():
    lic = (ROOT / "release" / "LICENSE.md").read_text()
    assert "CC BY 4.0" in lic and "creativecommons.org/licenses/by/4.0" in lic
    assert "Flickr" in lic
    readme = (ROOT / "release" / "README.md").read_text()
    needles = ("forget_ids.txt", "bad_labels.csv", "image_ids.txt", "SHA256SUMS",
               "partner_map.json", "partner_confusion.csv", "scripts/make_flips.py")  # fmt: skip
    for needle in needles:
        assert needle in readme


# ------------------------------------------------------------------ views (data disk)

_TEMP_VIEWS = ("_t_stale", "_t_partner32")


@pytest.fixture
def _cleanup():
    yield
    for name in _TEMP_VIEWS:
        shutil.rmtree(paths.views_dir() / name, ignore_errors=True)
        (paths.views_dir() / f"{name}.yaml").unlink(missing_ok=True)
    runs = paths.runs_dir() / "partner_map"
    shutil.rmtree(runs / "test-tiny", ignore_errors=True)  # validation plots of the script test
    if runs.is_dir() and not any(runs.iterdir()):
        runs.rmdir()


def _read_view_label(path: Path) -> np.ndarray:
    values = path.read_text().split()
    return np.array(values, dtype=np.float64).reshape(-1, 5).astype(np.float32)


def _ultralytics_labels(yaml_path: Path) -> dict[str, dict]:
    paths.setup_ultralytics()
    from ultralytics.cfg import get_cfg
    from ultralytics.data import build_yolo_dataset
    from ultralytics.data.utils import check_det_dataset

    data = check_det_dataset(str(yaml_path))
    ds = build_yolo_dataset(get_cfg(), data["train"], 4, data, mode="val", stride=32)
    return {Path(lb["im_file"]).stem: lb for lb in ds.labels}


@pytest.mark.slow
def test_view_labels():
    fs = flips.make_flipset("uniform", 0.05, 0)
    flips.build_views(fs)
    flips.build_retain_view(0.05, 0)
    root = paths.views_dir()
    bad = flips.flip_labels(fs)
    train = voc.split_ids("train")

    view = root / "uniform_r05_s0"
    assert sorted(p.stem for p in (view / "images").iterdir()) == train
    assert sorted(p.stem for p in (view / "labels").iterdir()) == train
    for image_id, arr in bad.items():
        np.testing.assert_array_equal(_read_view_label(view / "labels" / f"{image_id}.txt"), arr)
    forget = set(fs.forget_ids)
    others = [i for i in train if i not in forget]
    for image_id in np.random.default_rng(0).choice(others, 50, replace=False):
        got = _read_view_label(view / "labels" / f"{image_id}.txt")
        np.testing.assert_array_equal(got, voc.read_labels(image_id))
    assert yaml.safe_load((root / "uniform_r05_s0.yaml").read_text())["val"] == str(
        root / "val" / "images"
    )

    retain = root / "retain_r05_s0"
    want = flips.retain_ids(0.05, 0)
    assert sorted(p.stem for p in (retain / "images").iterdir()) == want
    assert sorted(p.stem for p in (retain / "labels").iterdir()) == want
    assert len(want) == 14_896 - 745

    for name in ("forget_bad_uniform_r05_s0", "forget_true_uniform_r05_s0"):
        cfg = yaml.safe_load((root / f"{name}.yaml").read_text())
        assert cfg["train"] == cfg["val"] == str(root / name / "images")
        assert sorted(p.stem for p in (root / name / "images").iterdir()) == list(fs.forget_ids)

    loaded = _ultralytics_labels(root / "forget_bad_uniform_r05_s0.yaml")
    assert sorted(loaded) == list(fs.forget_ids)
    for image_id, lb in loaded.items():
        assert lb["cls"].ravel().tolist() == bad[image_id][:, 0].tolist()
        np.testing.assert_allclose(lb["bboxes"], bad[image_id][:, 1:], atol=1e-6)
    loaded = _ultralytics_labels(root / "forget_true_uniform_r05_s0.yaml")
    for image_id, lb in loaded.items():
        assert lb["cls"].ravel().tolist() == voc.read_labels(image_id)[:, 0].tolist()


@pytest.mark.slow
def test_view_kept_when_unchanged():
    fs = flips.make_flipset("uniform", 0.05, 0)
    flips.build_views(fs)
    view = paths.views_dir() / "uniform_r05_s0" / "labels"
    sample = sorted(view.iterdir())[:200]
    before = {p: p.stat().st_mtime_ns for p in sample}
    assert flips.build_views(fs) == {
        "uniform_r05_s0": False, "forget_bad_uniform_r05_s0": False,
        "forget_true_uniform_r05_s0": False,
    }  # fmt: skip
    assert {p: p.stat().st_mtime_ns for p in sample} == before


@pytest.mark.slow
def test_changed_labels_not_served_from_old_cache(_cleanup):
    """Review case 4: a view is rebuilt with new labels after Ultralytics cached the old ones."""
    fs = flips.make_flipset("uniform", 0.05, 0)
    ids = list(fs.forget_ids[:40])
    bad = flips.flip_labels(fs)
    first = {i: bad[i] for i in ids}
    second = {}
    for i in ids:  # class XOR 1 keeps the digit count, so every label file keeps its size
        arr = first[i].copy()
        arr[:, 0] = arr[:, 0].astype(int) ^ 1
        second[i] = arr
    yaml_path, built = views.ensure_view("_t_stale", ids, first, val_view="_t_stale")
    assert built
    got = _ultralytics_labels(yaml_path)
    assert all(got[i]["cls"].ravel().tolist() == first[i][:, 0].tolist() for i in ids)
    labels_dir = paths.views_dir() / "_t_stale" / "labels"
    assert (paths.views_dir() / "_t_stale" / "labels.cache").is_file()
    sizes = {p.name: p.stat().st_size for p in labels_dir.iterdir()}

    assert views.ensure_view("_t_stale", ids, first, val_view="_t_stale")[1] is False
    assert views.ensure_view("_t_stale", ids, second, val_view="_t_stale")[1] is True
    assert {p.name: p.stat().st_size for p in labels_dir.iterdir()} == sizes
    got = _ultralytics_labels(yaml_path)
    assert all(got[i]["cls"].ravel().tolist() == second[i][:, 0].tolist() for i in ids)


# ------------------------------------------------------------------ partner-map script (GPU)


@pytest.mark.slow
@pytest.mark.gpu
def test_partner_script(tmp_path, _cleanup):
    real = ROOT / "release" / "partner_map.json"
    real_before = real.read_bytes() if real.exists() else None
    ids = voc.split_ids("train")[:32]
    data = views.make_view("_t_partner32", ids, None, val_view="_t_partner32")
    paths.setup_ultralytics()
    from ultralytics import YOLO

    model = YOLO(str(paths.pretrained("yolov8n.pt")))
    model.train(
        data=str(data), epochs=1, imgsz=320, batch=8, workers=0, device=0, seed=0,
        project=str(tmp_path / "runs"), name="tiny", exist_ok=True, amp=False, plots=False,
        val=False, verbose=False,
    )  # fmt: skip
    last = tmp_path / "runs" / "tiny" / "weights" / "last.pt"
    assert last.is_file()

    out = tmp_path / "out"
    cmd = [
        sys.executable, str(ROOT / "scripts" / "build_partner_map.py"), "--weights", str(last),
        "--source-run", "test-tiny", "--out-dir", str(out), "--batch", "16", "--workers", "0",
    ]  # fmt: skip
    env = {**os.environ, "YOLO_CONFIG_DIR": str(ROOT / ".ultralytics")}
    result = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    data = json.loads((out / "partner_map.json").read_text())
    assert len(data["pairs"]) == 10
    assert sorted(c for pair in data["pairs"] for c in pair) == list(range(20))
    assert data["source_run"] == "test-tiny"
    assert data["validation"]["imgsz"] == 320
    assert flips.load_partner_map(out / "partner_map.json") == {
        int(k): v for k, v in data["map"].items()
    }
    assert len((out / "partner_confusion.csv").read_text().splitlines()) == 21
    named = re.compile(r"\s+\d+ [a-z]+ - +\d+ [a-z]+")
    assert sum(bool(named.fullmatch(line)) for line in result.stdout.splitlines()) == 10
    assert (real.read_bytes() if real.exists() else None) == real_before  # real file untouched
