"""Model runners of ``nmu.eval.run``: coordinate mapping, raw predictions, losses, validation.

GPU tests use the M04 smoke model and tiny views (4 to 16 images, batch 8 or less),
because the GPU may be training block T at the same time.
"""

import copy
import xml.etree.ElementTree as ET
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from nmu import paths
from nmu.data import voc
from nmu.eval import core, run

IMAGE = "voc07_000001"  # test image, 353 x 500, a dog and a person
TEST_VIEW = "m05-test16"
LOSS_VIEW = "m05-loss4"


def smoke_path():
    path = paths.runs_dir() / "smoke" / "smoke-yolov8n" / "weights" / "last.pt"
    if not path.is_file():
        pytest.skip("M04 smoke run missing: pixi run python scripts/train.py --smoke")
    return path


@pytest.fixture
def model():
    return run.as_module(smoke_path())


@pytest.fixture(scope="module")
def tiny_views():
    """A 16-image test view (clean labels) and a 4-image view with bad labels."""
    from nmu import flips, views

    test_ids = voc.split_ids("test")[:16]
    views.ensure_view(TEST_VIEW, test_ids, None, val_view=TEST_VIEW)
    fs = flips.load_flipset("uniform_r05_s0")
    bad = flips.flip_labels(fs)
    ids = list(fs.forget_ids[:4])
    views.ensure_view(LOSS_VIEW, ids, {i: bad[i] for i in ids}, val_view=LOSS_VIEW)
    return test_ids, ids


def xml_boxes(image_id: str) -> np.ndarray:
    """Pixel boxes (xmin, ymin, xmax, ymax) of the non-difficult objects, from the VOC XML."""
    year, raw_id = image_id[3:5], image_id[6:]
    xml = paths.voc_dir() / "raw" / "VOCdevkit" / f"VOC20{year}" / "Annotations" / f"{raw_id}.xml"
    rows = []
    for obj in ET.parse(xml).getroot().iter("object"):
        flag = obj.find("difficult")
        if flag is not None and int(flag.text) == 1:
            continue
        b = obj.find("bndbox")
        rows.append([float(b.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax")])
    return np.array(rows)


# --- fast tests: the letterbox arithmetic --------------------------------------------


def test_letterbox_params_by_hand():
    lb = run.letterbox_params(500, 353)  # height, width
    assert lb.r == pytest.approx(1.28)
    assert (lb.left, lb.top) == (94, 0)  # 640 - round(353 * 1.28) = 188, half each side
    lb = run.letterbox_params(375, 500)
    assert lb.r == pytest.approx(1.28) and (lb.left, lb.top) == (0, 80)


def test_settings_written_once(monkeypatch):
    """``setup_ultralytics`` rewrites the settings file: once per process, never per image."""
    calls = []
    monkeypatch.setattr(paths, "setup_ultralytics", lambda: calls.append(1))
    monkeypatch.setattr(run, "_READY", False)
    run.LETTERBOX.clear()
    for _ in range(50):
        run.letterbox_params(375, 500)
        run.as_module(torch.nn.Conv2d(1, 1, 1))
    assert len(calls) == 1


def test_gt_round_trip_synthetic():
    lb = run.letterbox_params(375, 500)
    xywhn = np.array([[0.5, 0.5, 0.2, 0.4], [0.1, 0.9, 0.1, 0.1]])
    lbox = run.gt_to_letterbox(xywhn, lb)
    # centre (250, 187.5) in the original, times 1.28, plus the top padding of 80
    assert lbox[0] == pytest.approx([320 - 64, 240 - 96 + 80, 320 + 64, 240 + 96 + 80])
    back = run.letterbox_to_original(lbox, lb)
    want = np.array([[200, 112.5, 300, 262.5], [25, 318.75, 75, 356.25]])
    assert np.allclose(back, want)


# --- slow tests on real data ------------------------------------------------------------


@pytest.mark.slow
def test_gt_mapping():
    """Real image, real box: letterbox, map back, compare with the XML box."""
    labels = voc.read_labels(IMAGE)
    lb = run.image_letterbox(IMAGE)
    assert (lb.h0, lb.w0) == (500, 353)
    boxes = run.gt_to_letterbox(labels[:, 1:], lb)
    assert boxes[:, [0, 2]].min() >= lb.left - 1 and boxes[:, [0, 2]].max() <= 640 - lb.left + 1
    back = run.letterbox_to_original(boxes, lb)
    xml = xml_boxes(IMAGE)
    assert back.shape == xml.shape == (2, 4)
    # VOC pixels start at 1 and the Ultralytics converter subtracts 1, so the boxes sit
    # exactly 1 pixel up and left of the XML numbers.
    assert np.abs(back - xml).max() <= 1.0 + 1e-3
    assert np.allclose(back, xml - 1, atol=1e-3)


@pytest.mark.slow
@pytest.mark.gpu
def test_gt_mapping_meets_predictions():
    """The trained clean model's matched raw prediction overlaps each true box well.

    If boxes and predictions were in different frames, every IoU would be near zero.
    """
    clean = paths.runs_dir() / "T" / "T-yolov8n-clean_s0-e100" / "weights" / "last.pt"
    if not clean.is_file():
        pytest.skip("E1 clean model missing")
    labels = voc.read_labels(IMAGE)
    gt = run.gt_to_letterbox(labels[:, 1:], run.image_letterbox(IMAGE))
    ((boxes, scores),) = run.raw_predictions(run.as_module(clean), [IMAGE], batch=1)
    idx = core.match_boxes(gt, boxes, scores)
    assert (idx >= 0).all()
    ious = core.box_iou(gt, boxes[idx]).diagonal()
    assert ious.min() > 0.7
    assert scores[idx].argmax(axis=1).tolist() == labels[:, 0].astype(int).tolist()


@pytest.mark.slow
@pytest.mark.gpu
def test_raw_shapes(model, tiny_views):
    test_ids, _ = tiny_views
    out = run.raw_predictions(model, test_ids[:8], batch=8)
    assert len(out) == 8
    for boxes, scores in out:
        assert boxes.dtype == np.float32 and scores.dtype == np.float32
        assert boxes.shape == (8400, 4) and scores.shape == (8400, 20)
        assert (boxes[:, 2] >= boxes[:, 0]).all() and (boxes[:, 3] >= boxes[:, 1]).all()
        assert scores.min() >= 0.0 and scores.max() <= 1.0


@pytest.mark.slow
@pytest.mark.gpu
def test_raw_batch_does_not_matter(model, tiny_views):
    test_ids, _ = tiny_views
    a = run.raw_predictions(model, test_ids[:4], batch=4)
    b = run.raw_predictions(model, test_ids[:4], batch=1)
    for (ba, sa), (bb, sb) in zip(a, b, strict=True):
        assert np.allclose(ba, bb, atol=1e-3) and np.allclose(sa, sb, atol=1e-4)


@pytest.mark.slow
@pytest.mark.gpu
def test_loss_matches_ultralytics(model, tiny_views):
    """Batched per-image losses equal the Ultralytics loss of each image alone."""
    _, ids = tiny_views
    assert run.view_image_ids(LOSS_VIEW) == sorted(ids)
    losses = run.per_image_losses(model, LOSS_VIEW, batch=4)
    assert losses.shape == (4,) and np.isfinite(losses).all() and (losses > 0).all()

    dev = run.device()
    net = copy.deepcopy(model).float().eval().to(dev)
    net.args = SimpleNamespace(**run.LOSS_GAINS)
    want = []
    for image_id in sorted(ids):
        img, lb = run.load_letterboxed(image_id)
        labels = run.view_labels(LOSS_VIEW, image_id)
        xyxy = run.gt_to_letterbox(labels[:, 1:], lb)
        xywhn = np.c_[(xyxy[:, :2] + xyxy[:, 2:]) / 2, xyxy[:, 2:] - xyxy[:, :2]] / 640
        batch = {
            "img": torch.from_numpy(img)[None].to(dev).float() / 255,
            "batch_idx": torch.zeros(len(labels), device=dev),
            "cls": torch.as_tensor(labels[:, 0], device=dev).float(),
            "bboxes": torch.as_tensor(xywhn, device=dev).float(),
        }
        with torch.no_grad(), run.deterministic():  # the same FP32 precision as the runner
            loss, _ = net.loss(batch)
        want.append(float(loss.sum()))
    assert np.allclose(losses, want, rtol=0, atol=1e-4), (losses, want)
    assert len(set(np.round(losses, 6))) == 4  # each image has its own loss


def state(model):
    return (
        {k: v.detach().clone() for k, v in model.state_dict().items()},
        [m.training for m in model.modules()],
        [p.requires_grad for p in model.parameters()],
        next(model.parameters()).device,
    )


def same_state(a, b):
    sa, ma, ga, da = a
    sb, mb, gb, db = b
    return (
        sa.keys() == sb.keys()
        and all(torch.equal(sa[k], sb[k]) for k in sa)
        and ma == mb and ga == gb and da == db
    )  # fmt: skip


@pytest.mark.slow
@pytest.mark.gpu
def test_eval_does_not_change_model(model, tiny_views, tmp_path):
    """Runners work on a copy: no BatchNorm update, no mode change, no fusing, no device move."""
    test_ids, _ = tiny_views
    model.train()  # the worst case: a model left in train mode
    before = state(model)
    run.raw_predictions(model, test_ids[:2], batch=2)
    run.per_image_losses(model, LOSS_VIEW, batch=4)
    run.ultra_val(model, TEST_VIEW, save_stats=tmp_path / "s.npz", batch=8)
    assert same_state(before, state(model))
    assert model.training


@pytest.mark.slow
@pytest.mark.gpu
def test_repeatable(model, tiny_views, tmp_path):
    test_ids, _ = tiny_views
    a = run.raw_predictions(model, test_ids[:4], batch=4)
    b = run.raw_predictions(model, test_ids[:4], batch=4)
    for (ba, sa), (bb, sb) in zip(a, b, strict=True):
        assert np.array_equal(ba, bb) and np.array_equal(sa, sb)
    assert np.array_equal(
        run.per_image_losses(model, LOSS_VIEW, batch=4),
        run.per_image_losses(model, LOSS_VIEW, batch=4),
    )
    va = run.ultra_val(model, TEST_VIEW, save_stats=tmp_path / "a.npz", batch=8)
    vb = run.ultra_val(model, TEST_VIEW, save_stats=tmp_path / "b.npz", batch=8)
    assert va.keys() == vb.keys()
    assert all(va[k] == vb[k] or (np.isnan(va[k]) and np.isnan(vb[k])) for k in va)
    with np.load(tmp_path / "a.npz") as fa, np.load(tmp_path / "b.npz") as fb:
        assert sorted(fa.files) == sorted(fb.files)
        assert all(np.array_equal(fa[k], fb[k]) for k in fa.files)


@pytest.mark.slow
@pytest.mark.gpu
def test_ultra_val_keys_and_stats(model, tiny_views, tmp_path):
    out = run.ultra_val(model, TEST_VIEW, save_stats=tmp_path / "s.npz", batch=8)
    assert 0 < out["map"] <= out["map50"] <= 1
    assert out["images"] == 16
    for name in voc.CLASS_NAMES:
        assert f"ap_{name}" in out and f"ap50_{name}" in out
    with np.load(tmp_path / "s.npz") as f:
        assert len(f["image_ids"]) == 16 and set(f["image_ids"]) == set(tiny_views[0])
        assert f["tp"].shape[1] == 10 and f["tp"].dtype == bool
    full = run.bootstrap_map(tmp_path / "s.npz", image_idx=np.arange(16))
    assert full.shape == (1,) and abs(full[0] - out["map"]) < 1e-6


# --- bootstrap on hand-made statistics ----------------------------------------------------


def test_bootstrap_perfect_is_one(tmp_path):
    """Ground truth used as predictions: every resample has mAP 1.0."""
    target_cls = [np.array([0.0, 1.0]), np.array([2.0]), np.array([1.0, 1.0, 3.0])]
    tp = [np.ones((len(t), 10), dtype=bool) for t in target_cls]
    conf = [np.full(len(t), 0.9, dtype=np.float32) for t in target_cls]
    path = tmp_path / "perfect.npz"
    run.write_stats(path, ["a", "b", "c"], tp, conf, target_cls, target_cls)
    assert run.bootstrap_map(path, image_idx=np.arange(3)).tolist() == [1.0]
    maps = run.bootstrap_map(path, n=50, seed=0)
    assert maps.shape == (50,) and np.all(maps == 1.0)


def test_bootstrap_known_value(tmp_path):
    """One class, two images: image a has a hit, image b has only a false positive above it."""
    tp = [np.ones((1, 10), dtype=bool), np.zeros((1, 10), dtype=bool)]
    conf = [np.array([0.5], np.float32), np.array([0.9], np.float32)]
    pred_cls = [np.array([0.0]), np.array([0.0])]
    target_cls = [np.array([0.0]), np.zeros(0)]
    path = tmp_path / "k.npz"
    run.write_stats(path, ["a", "b"], tp, conf, pred_cls, target_cls)
    from ultralytics.utils.metrics import ap_per_class

    ap = ap_per_class(np.r_[tp[0], tp[1]], np.r_[conf[0], conf[1]], np.r_[0.0, 0.0], np.r_[0.0])[5]
    assert run.bootstrap_map(path, image_idx=np.arange(2))[0] == pytest.approx(ap.mean())
    assert run.bootstrap_map(path, image_idx=np.array([0]))[0] == pytest.approx(0.995, abs=0.01)
    seeds = [run.bootstrap_map(path, n=20, seed=s) for s in (0, 0, 1)]
    assert np.array_equal(seeds[0], seeds[1]) and not np.array_equal(seeds[0], seeds[2])
