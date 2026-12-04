import numpy as np
import pytest
import yaml

from nmu import views
from nmu.data import voc
from nmu.paths import views_dir, voc_dir

pytestmark = pytest.mark.slow  # views need the real VOC images


@pytest.fixture
def ids():
    return voc.split_ids("train")[:20]


@pytest.fixture(autouse=True)
def _cleanup():
    yield
    import shutil

    for name in ("_t_files", "_t_class7", "_t_rebuild", "_t_bad"):
        shutil.rmtree(views_dir() / name, ignore_errors=True)
        (views_dir() / f"{name}.yaml").unlink(missing_ok=True)


def test_link_mode():
    mode = views.link_mode()
    assert mode in ("symlink", "hardlink")
    assert views.link_mode() == mode  # cached
    src = voc_dir() / "_linktest_src.bin"
    dst = voc_dir() / "_linktest_dst.bin"
    try:
        src.write_bytes(b"abc123")
        dst.unlink(missing_ok=True)
        views._link(src, dst)
        assert dst.read_bytes() == b"abc123"
    finally:
        src.unlink(missing_ok=True)
        dst.unlink(missing_ok=True)


def test_view_files(ids):
    yaml_path = views.make_view("_t_files", ids)
    view = views_dir() / "_t_files"
    assert yaml_path == views_dir() / "_t_files.yaml"
    assert sorted(p.name for p in (view / "images").iterdir()) == [f"{i}.jpg" for i in ids]
    assert sorted(p.name for p in (view / "labels").iterdir()) == [f"{i}.txt" for i in ids]
    for i in ids:  # clean labels when labels is None
        assert (view / "labels" / f"{i}.txt").read_bytes() == (
            voc_dir() / "labels_clean" / f"{i}.txt"
        ).read_bytes()
        assert (view / "images" / f"{i}.jpg").read_bytes() == voc.image_path(i).read_bytes()
    cfg = yaml.safe_load(yaml_path.read_text())
    assert cfg["train"] == str(view / "images")
    assert cfg["val"] == str(views_dir() / "val" / "images")
    assert cfg["names"] == voc.CLASS_NAMES and cfg["nc"] == 20


def test_missing_labels_is_error(ids):
    labels = {i: np.zeros((0, 5), np.float32) for i in ids[:-1]}
    with pytest.raises(ValueError, match=ids[-1]):
        views.make_view("_t_bad", ids, labels)


def test_unknown_val_view_is_error(ids):
    with pytest.raises(FileNotFoundError, match="nope"):
        views.make_view("_t_bad", ids, val_view="nope")


def test_bad_view_id():
    for bad in ("", "a/b", "..", "x y/"):
        with pytest.raises(ValueError):
            views.make_view(bad, [])


def test_view_labels_used_by_ultralytics(ids):
    from nmu.paths import setup_ultralytics

    setup_ultralytics()
    from ultralytics.cfg import get_cfg
    from ultralytics.data import build_yolo_dataset
    from ultralytics.data.utils import check_det_dataset

    labels = {i: np.array([[7, 0.5, 0.5, 0.2, 0.2], [7, 0.3, 0.3, 0.1, 0.1]], np.float32) for i in ids}
    yaml_path = views.make_view("_t_class7", ids, labels)
    data = check_det_dataset(str(yaml_path))
    ds = build_yolo_dataset(get_cfg(), data["train"], 4, data, mode="val", stride=32)
    assert len(ds.labels) == 20
    classes = np.concatenate([lb["cls"].ravel() for lb in ds.labels])
    assert len(classes) == 40 and set(classes.tolist()) == {7.0}
    assert (views_dir() / "_t_class7" / "labels.cache").is_file()
    for lb in ds.labels:  # label files really come from the view, not from voc/labels
        assert str(views_dir() / "_t_class7" / "labels") in str(lb["im_file"]).replace(
            "/images/", "/labels/"
        )


def test_view_rebuild(ids):
    views.make_view("_t_rebuild", ids)
    cache = views_dir() / "_t_rebuild" / "labels.cache"
    cache.write_bytes(b"stale")
    other = {i: np.array([[3, 0.5, 0.5, 0.5, 0.5]], np.float32) for i in ids[:5]}
    views.make_view("_t_rebuild", ids[:5], other)
    view = views_dir() / "_t_rebuild"
    assert not cache.exists()
    assert len(list((view / "images").iterdir())) == 5  # old links removed
    assert len(list((view / "labels").iterdir())) == 5
    txt = (view / "labels" / f"{ids[0]}.txt").read_text()
    assert txt == "3 0.5 0.5 0.5 0.5\n"


def test_base_views_exist():
    for name, n in (("clean", 14896), ("val", 1655), ("test", 4952)):
        assert len(list((views_dir() / name / "labels").iterdir())) == n
        cfg = yaml.safe_load((views_dir() / f"{name}.yaml").read_text())
        assert cfg["train"] == str(views_dir() / name / "images")
    assert yaml.safe_load((views_dir() / "clean.yaml").read_text())["val"] == str(
        views_dir() / "val" / "images"
    )
    assert yaml.safe_load((views_dir() / "test.yaml").read_text())["val"] == str(
        views_dir() / "test" / "images"
    )
