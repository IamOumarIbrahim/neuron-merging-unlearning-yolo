import hashlib
import random
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import pytest

from nmu.data import voc
from nmu.paths import repo_root, voc_dir

EXPECTED_NAMES = [
    "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat", "chair", "cow",
    "diningtable", "dog", "horse", "motorbike", "person", "pottedplant", "sheep", "sofa",
    "train", "tvmonitor",
]  # fmt: skip


def test_class_names():
    assert voc.CLASS_NAMES == EXPECTED_NAMES


def test_class_names_match_ultralytics_yaml():
    import ultralytics
    import yaml

    path = __import__("pathlib").Path(ultralytics.__file__).parent / "cfg/datasets/VOC.yaml"
    names = yaml.safe_load(path.read_text())["names"]
    assert voc.CLASS_NAMES == [names[i] for i in range(20)]


def test_conversion_formula():
    # Formula copied from Ultralytics VOC.yaml. Hand-computed with VOC's 1-based pixels.
    x, y, w, h = voc.convert_box((500, 375), [48, 195, 240, 371])
    assert x == pytest.approx(120.5 / 500, abs=1e-9)  # ((48+195)/2 - 1) / 500
    assert w == pytest.approx(147 / 500, abs=1e-9)
    assert y == pytest.approx(304.5 / 375, abs=1e-9)  # ((240+371)/2 - 1) / 375
    assert h == pytest.approx(131 / 375, abs=1e-9)
    # a box over the full 100 x 50 image: centre (1+100)/2-1 = 49.5, size 99
    got = voc.convert_box((100, 50), [1, 100, 1, 50])
    assert got == pytest.approx((0.495, 0.49, 0.99, 0.98), abs=1e-9)
    # a one-pixel box at the top-left corner
    got = voc.convert_box((200, 100), [1, 1, 1, 1])
    assert got == pytest.approx((0.0, 0.0, 0.0, 0.0), abs=1e-9)


XML = """<annotation><size><width>500</width><height>375</height><depth>3</depth></size>
<object><name>dog</name><difficult>0</difficult>
<bndbox><xmin>48</xmin><ymin>240</ymin><xmax>195</xmax><ymax>371</ymax></bndbox></object>
<object><name>person</name>
<bndbox><xmin>8</xmin><ymin>12</ymin><xmax>352</xmax><ymax>498</ymax></bndbox></object>
<object><name>cat</name><difficult>1</difficult>
<bndbox><xmin>10</xmin><ymin>20</ymin><xmax>30</xmax><ymax>40</ymax></bndbox></object>
</annotation>"""


def test_parse_annotation(tmp_path):
    f = tmp_path / "a.xml"
    f.write_text(XML)
    kept, difficult = voc.parse_annotation(f)
    # missing <difficult> counts as 0, so person is kept
    assert [r[0] for r in kept] == [11, 14]
    assert [r[0] for r in difficult] == [7]
    assert kept[0][1:] == pytest.approx(voc.convert_box((500, 375), [48, 195, 240, 371]), abs=1e-12)


def test_split_deterministic(tmp_path):
    pool = [f"voc07_{i:06d}" for i in range(5011)] + [f"voc12_2008_{i:06d}" for i in range(11540)]
    test = [f"voc07_t{i:06d}" for i in range(4952)]
    a = voc.compute_splits(pool, test)
    b = voc.compute_splits(list(reversed(pool)), test)  # input order must not matter
    assert a == b
    assert len(a["pool"]) == 16551
    assert len(a["val"]) == 1655 and len(a["train"]) == 14896 and len(a["test"]) == 4952
    for name in a:
        assert a[name] == sorted(a[name])
    voc.write_splits(a, tmp_path / "one", root=tmp_path)
    voc.write_splits(b, tmp_path / "two", root=tmp_path)
    s1 = (tmp_path / "one" / "SHA256SUMS").read_text().replace("one/", "")
    s2 = (tmp_path / "two" / "SHA256SUMS").read_text().replace("two/", "")
    assert s1 == s2
    assert "one/train.txt" in (tmp_path / "one" / "SHA256SUMS").read_text()


def test_split_overlap_with_test_is_error():
    with pytest.raises(ValueError, match="overlap"):
        voc.compute_splits(["voc07_000001", "voc07_000002"], ["voc07_000002"])


# ---------------------------------------------------------------- real data (slow)



@pytest.mark.slow
def test_counts():
    voc.prepare()
    assert len(voc.split_ids("pool")) == 5011 + 11540 == 16551
    assert len(voc.split_ids("val")) == 1655
    assert len(voc.split_ids("train")) == 14896
    assert len(voc.split_ids("test")) == 4952
    assert sum(i.startswith("voc07_") for i in voc.split_ids("pool")) == 5011
    assert sum(i.startswith("voc12_") for i in voc.split_ids("pool")) == 11540


@pytest.mark.slow
def test_disjoint():
    train, val, test = (set(voc.split_ids(n)) for n in ("train", "val", "test"))
    pool = set(voc.split_ids("pool"))
    assert not train & val and not train & test and not val & test
    assert train | val == pool


@pytest.mark.slow
def test_split_files_match_sums():
    out = repo_root() / "release" / "splits"
    for line in (out / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ")
        assert hashlib.sha256((repo_root() / name).read_bytes()).hexdigest() == digest


def _sha1(path):
    return hashlib.sha1(path.read_bytes()).hexdigest()


@pytest.mark.slow
def test_no_content_leak():
    test_hashes = {_sha1(voc.image_path(i)) for i in voc.split_ids("test")}
    assert len(test_hashes) > 4900
    leaks = [i for i in voc.split_ids("pool") if _sha1(voc.image_path(i)) in test_hashes]
    assert leaks == []


@pytest.mark.slow
def test_labels_valid():
    labels_dir = voc_dir() / "labels_clean"
    ids = voc.split_ids("pool") + voc.split_ids("test")
    for image_id in ids:
        assert (labels_dir / f"{image_id}.txt").is_file(), image_id
        assert voc.image_path(image_id).is_file(), image_id
        arr = voc.read_labels(image_id)
        assert arr.dtype == np.float32 and arr.ndim == 2 and arr.shape[1] == 5
        if len(arr):
            assert np.all(arr[:, 0] == arr[:, 0].astype(int))
            assert arr[:, 0].min() >= 0 and arr[:, 0].max() <= 19
            assert arr[:, 1:].min() >= 0.0 and arr[:, 1:].max() <= 1.0, image_id


@pytest.mark.slow
def test_no_difficult_in_labels():
    rng = random.Random(1)
    ids = rng.sample(voc.split_ids("pool") + voc.split_ids("test"), 50)
    devkit = voc_dir() / "raw" / "VOCdevkit"
    n_difficult_total = 0
    for image_id in ids:
        year = "2007" if image_id.startswith("voc07_") else "2012"
        raw_id = image_id.split("_", 1)[1]
        root = ET.parse(devkit / f"VOC{year}" / "Annotations" / f"{raw_id}.xml").getroot()
        diff = sum(1 for o in root.iter("object") if int(o.findtext("difficult", "0")) == 1)
        total = len(list(root.iter("object")))
        n_difficult_total += diff
        assert len(voc.read_labels(image_id)) == total - diff, image_id
        side = voc_dir() / "difficult" / f"{image_id}.txt"
        assert len(side.read_text().split("\n")) - 1 == diff, image_id
    assert n_difficult_total > 0  # the sample really contains difficult objects


@pytest.mark.slow
def test_empty_label_shape():
    for image_id in voc.split_ids("pool"):
        if (voc_dir() / "labels_clean" / f"{image_id}.txt").stat().st_size == 0:
            assert voc.read_labels(image_id).shape == (0, 5)
            return


@pytest.mark.slow
def test_counts_csv():
    df = pd.read_csv(repo_root() / "results" / "data_counts.csv")
    assert list(df["split"]) == ["train", "val", "test"]
    assert list(df.columns[:4]) == ["split", "images", "boxes", "difficult_boxes"]
    assert list(df.columns[4:]) == voc.CLASS_NAMES
    assert list(df["images"]) == [14896, 1655, 4952]
    assert (df[voc.CLASS_NAMES].sum(axis=1) == df["boxes"]).all()
    for split in ("train", "val", "test"):
        row = df[df["split"] == split].iloc[0]
        boxes = sum(len(voc.read_labels(i)) for i in voc.split_ids(split))
        assert row["boxes"] == boxes


@pytest.mark.slow
def test_prepare_twice_changes_nothing():
    def snapshot():
        files = [repo_root() / "release" / "splits" / n for n in ("SHA256SUMS", "train.txt")]
        files += [repo_root() / "results" / "data_counts.csv", repo_root() / "release" / "voc_sources.csv"]
        return [hashlib.sha256(f.read_bytes()).hexdigest() for f in files]

    before = snapshot()
    voc.prepare()
    assert snapshot() == before
