"""``nmu.unlearn.losses`` (the detection-loss helper) and ``nmu.unlearn.loaders``.

The fast tests build a randomly initialised YOLOv8n on the CPU or use hand-made
tensors. The GPU test uses the M04 smoke models and four test images.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from nmu import paths
from nmu.data import voc
from nmu.eval import run
from nmu.unlearn import losses

NC = 20


def random_yolov8n() -> torch.nn.Module:
    run.ultralytics_ready()
    from ultralytics.nn.tasks import DetectionModel

    torch.manual_seed(0)
    return DetectionModel("yolov8n.yaml", nc=NC, verbose=False).float()


def synthetic_batch(n_images: int, cls: int | None = None, imgsz: int = 320, seed: int = 0):
    """Random images and 1 to 3 boxes per image (normalised x y w h), as a loader gives them."""
    rng = np.random.default_rng(seed)
    rows = []
    for k in range(n_images):
        for _ in range(int(rng.integers(1, 4))):
            w, h = rng.uniform(0.15, 0.5, size=2)
            x, y = rng.uniform(w / 2, 1 - w / 2), rng.uniform(h / 2, 1 - h / 2)
            c = cls if cls is not None else int(rng.integers(0, NC))
            rows.append([k, c, x, y, w, h])
    t = torch.tensor(rows, dtype=torch.float32)
    img = torch.from_numpy(rng.random((n_images, 3, imgsz, imgsz), dtype=np.float32))
    return {"img": img, "batch_idx": t[:, 0], "cls": t[:, 1:2], "bboxes": t[:, 2:]}


def smoke_path(name: str):
    path = paths.runs_dir() / "smoke" / f"smoke-{name}" / "weights" / "last.pt"
    if not path.is_file():
        pytest.skip("M04 smoke run missing: pixi run python scripts/train.py --smoke")
    return path


# --- fast ----------------------------------------------------------------------------------


def test_assign_classes():
    """With every label set to class 3, every positive anchor is assigned class 3."""
    model = random_yolov8n().train()
    batch = synthetic_batch(4, cls=3)
    det = losses.DetLoss(model)
    a = det.assign(model(batch["img"]), batch)
    assert a.fg_mask.dtype == torch.bool and a.fg_mask.any()
    assert (a.assigned_cls[a.fg_mask] == 3).all()
    assert (a.assigned_cls[~a.fg_mask] == -1).all()
    assert (a.target_scores[~a.fg_mask] == 0).all()
    assert (a.target_scores[..., [c for c in range(NC) if c != 3]] == 0).all()
    assert a.pred_scores_logits.shape == (4, a.fg_mask.shape[1], NC)
    assert a.pred_distri.shape == (4, a.fg_mask.shape[1], 64)
    assert a.pred_scores_logits.requires_grad and a.pred_distri.requires_grad


def test_assign_mixed_classes_follow_boxes():
    """Each positive anchor carries the class of the box it is matched to."""
    model = random_yolov8n().train()
    batch = synthetic_batch(3, seed=5)
    det = losses.DetLoss(model)
    a = det.assign(model(batch["img"]), batch)
    for k in range(3):
        allowed = set(batch["cls"][batch["batch_idx"] == k, 0].long().tolist())
        assert set(a.assigned_cls[k][a.fg_mask[k]].tolist()) <= allowed


def test_detloss_keeps_model_args():
    """Building the criterion must not change the model (its ``args`` stays as it was)."""
    model = random_yolov8n()
    model.args = {"box": 1.0}
    losses.DetLoss(model)
    assert model.args == {"box": 1.0}


def test_forget_class_term():
    """Negative-label term: sum of softplus(z_bad) over positive anchors / Ultralytics normaliser.

    Its gradient is zero for every other class at positive anchors and positive for the
    bad class, so a descent step lowers only the bad-class logit.
    """
    torch.manual_seed(0)
    logits = (torch.randn(2, 7, NC) * 3).requires_grad_(True)
    fg = torch.zeros(2, 7, dtype=torch.bool)
    fg[0, [1, 4]] = True
    fg[1, [0, 2, 6]] = True
    assigned = torch.full((2, 7), -1, dtype=torch.long)
    assigned[0, 1], assigned[0, 4] = 3, 17
    assigned[1, 0], assigned[1, 2], assigned[1, 6] = 0, 3, 19
    norm = torch.tensor(2.37)

    # All anchors positive: the class term is the negative-label term alone.
    all_fg = torch.ones(2, 7, dtype=torch.bool)
    all_cls = assigned.clamp(min=0)
    term = losses.forget_cls_loss(logits, all_fg, all_cls, norm)
    z_bad = logits.gather(-1, all_cls[..., None])[..., 0]
    assert torch.allclose(term, F.softplus(z_bad).sum() / norm, rtol=1e-6)
    assert torch.allclose(F.softplus(z_bad), -torch.log1p(-torch.sigmoid(z_bad)), rtol=1e-5)

    # Mixed: background anchors get the ordinary BCE with target 0 on every class.
    term = losses.forget_cls_loss(logits, fg, assigned, norm)
    z = logits.detach()
    want = sum(F.softplus(z[b, i, assigned[b, i]]) for b, i in fg.nonzero().tolist())
    want = want + F.binary_cross_entropy_with_logits(
        z[~fg], torch.zeros_like(z[~fg]), reduction="sum"
    )
    assert torch.allclose(term, want / norm, rtol=1e-5)

    term.backward()
    g = logits.grad
    for b, i in fg.nonzero().tolist():
        bad = int(assigned[b, i])
        others = [c for c in range(NC) if c != bad]
        assert (g[b, i, others] == 0).all()
        assert g[b, i, bad] > 0  # a descent step lowers z_bad
        assert torch.allclose(g[b, i, bad], torch.sigmoid(z[b, i, bad]) / norm, rtol=1e-5)
    assert (g[~fg] > 0).all()  # background: pushed towards "no object"


def test_forget_cls_loss_is_bounded():
    """softplus(z) -> 0 as z -> -inf: the term cannot run to minus infinity."""
    logits = torch.full((1, 3, NC), -50.0)
    term = losses.forget_cls_loss(
        logits, torch.ones(1, 3, dtype=torch.bool), torch.zeros(1, 3, dtype=torch.long),
        torch.tensor(1.0),
    )  # fmt: skip
    assert 0 <= float(term) < 1e-15


def test_kl_zero_for_identical():
    torch.manual_seed(1)
    logits = torch.randn(2, 9, NC) * 4
    distri = torch.randn(2, 9, 64) * 3
    mask = torch.zeros(2, 9, dtype=torch.bool)
    mask[0, 2] = mask[1, 5] = True
    for m in (None, mask):
        assert float(losses.kl_cls(logits, logits.clone(), m)) == 0.0
        assert float(losses.kl_box(distri, distri.clone(), m)) == 0.0
        assert float(losses.kl_cls(logits, logits + torch.randn_like(logits), m)) > 0
        assert float(losses.kl_box(distri, distri + torch.randn_like(distri), m)) > 0


def test_kl_cls_by_hand():
    """Binary KL per class at temperature T, summed over classes, averaged over masked anchors."""
    t = torch.tensor([[[2.0, -1.0], [0.5, 0.5], [9.0, 9.0]]])
    s = torch.tensor([[[0.0, 1.0], [0.5, -0.5], [-9.0, 0.0]]])
    mask = torch.tensor([[True, True, False]])
    T = 4.0

    def kl(a, b):
        p, q = 1 / (1 + np.exp(-a / T)), 1 / (1 + np.exp(-b / T))
        return p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))

    want = (kl(2, 0) + kl(-1, 1) + kl(0.5, 0.5) + kl(0.5, -0.5)) / 2
    assert float(losses.kl_cls(t, s, mask, T=T)) == pytest.approx(want, rel=1e-5)
    empty = torch.zeros(1, 3, dtype=torch.bool)
    assert float(losses.kl_cls(t, s, empty)) == 0.0  # no anchor: no term


def test_kl_box_by_hand():
    """KL over the DFL bins of each side, averaged over the 4 sides and the masked anchors."""
    torch.manual_seed(2)
    t, s = torch.randn(1, 2, 4 * 16), torch.randn(1, 2, 4 * 16)
    pt = torch.softmax(t.view(1, 2, 4, 16), -1)
    ps = torch.softmax(s.view(1, 2, 4, 16), -1)
    per_side = (pt * (pt.log() - ps.log())).sum(-1)  # (1, 2, 4)
    mask = torch.tensor([[False, True]])
    assert float(losses.kl_box(t, s, mask)) == pytest.approx(float(per_side[0, 1].mean()), rel=1e-5)
    assert float(losses.kl_box(t, s, None)) == pytest.approx(float(per_side.mean()), rel=1e-5)


def test_forget_loss_box_terms_are_ordinary():
    """L_forget keeps the ordinary box and DFL losses: only the class term differs from L_yolo."""
    model = random_yolov8n().train()
    batch = synthetic_batch(2, seed=3)
    det = losses.DetLoss(model)
    preds = model(batch["img"])
    yolo = det.yolo_parts(preds, batch)
    forget = det.forget_parts(preds, batch)
    assert torch.equal(yolo["box"], forget["box"]) and torch.equal(yolo["dfl"], forget["dfl"])
    assert not torch.equal(yolo["cls"], forget["cls"])
    n = len(batch["img"])
    assert torch.allclose(det.forget(preds, batch), sum(forget.values()) * n)


# --- GPU ----------------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.parametrize("name", ["yolov8n", "yolo11n"])
def test_yolo_loss_matches_ultralytics(name):
    """``DetLoss.yolo`` equals the Ultralytics ``v8DetectionLoss`` on the same batch."""
    from ultralytics.utils.loss import v8DetectionLoss

    model = run.as_module(smoke_path(name)).float().to(run.device()).train()
    dev = run.device()
    ids = voc.split_ids("test")[:4]
    imgs, rows = [], []
    for k, image_id in enumerate(ids):
        img, lb = run.load_letterboxed(image_id)
        imgs.append(torch.from_numpy(img))
        labels = voc.read_labels(image_id)
        xyxy = run.gt_to_letterbox(labels[:, 1:], lb)
        xywhn = np.c_[(xyxy[:, :2] + xyxy[:, 2:]) / 2, xyxy[:, 2:] - xyxy[:, :2]] / run.IMGSZ
        rows.append(np.c_[np.full(len(labels), k), labels[:, :1], xywhn])
    t = torch.as_tensor(np.concatenate(rows), dtype=torch.float32, device=dev)
    batch = {"img": torch.stack(imgs).to(dev).float() / 255, "batch_idx": t[:, 0],
             "cls": t[:, 1:2], "bboxes": t[:, 2:]}  # fmt: skip
    with run.deterministic():
        preds = model(batch["img"])
        ours = losses.DetLoss(model).yolo(preds, batch)
        model.args = SimpleNamespace(**run.LOSS_GAINS)
        theirs = v8DetectionLoss(model)(preds, batch)[0].sum()
    assert torch.isfinite(ours) and ours > 0
    assert abs(float(ours) - float(theirs)) <= 1e-5 * max(1.0, abs(float(theirs))), (ours, theirs)

    # The eval-mode output (a tuple) gives the same loss.
    model.eval()
    with run.deterministic(), torch.no_grad():
        a = losses.DetLoss(model).yolo(model(batch["img"]), batch)
        model.args = SimpleNamespace(**run.LOSS_GAINS)
        b = v8DetectionLoss(model)(model(batch["img"]), batch)[0].sum()
    assert abs(float(a) - float(b)) <= 1e-5 * max(1.0, abs(float(b)))


# --- slow: the loaders on the real views ----------------------------------------------------


@pytest.mark.slow
def test_retain_loader_clean():
    """A full pass of the retain loader sees every retain image once and no forget image."""
    from nmu import flips
    from nmu.unlearn import loaders

    flip_id = "uniform_r05_s0"
    fs = flips.load_flipset(flip_id)
    forget = set(fs.forget_ids)
    retain, forget_loader = loaders.make_loaders(flip_id, seed=0, batch=16, imgsz=320, workers=4)
    seen = []
    for batch in retain:
        seen += [loaders.image_id(f) for f in batch["im_file"]]
        assert batch["img"].shape[1:] == (3, 320, 320)
    assert not forget & set(seen)
    assert sorted(seen) == sorted(flips.retain_ids(0.05, 0))

    # The forget loader holds exactly the forget images, with their bad labels.
    ds = forget_loader.dataset
    assert sorted(loaders.image_id(f) for f in ds.im_files) == sorted(forget)
    bad = flips.flip_labels(fs)
    for f, lab in zip(ds.im_files, ds.labels, strict=True):
        want = bad[loaders.image_id(f)][:, 0]
        assert np.array_equal(lab["cls"][:, 0], want)


@pytest.mark.slow
def test_retain_view_with_forget_image_is_refused(tmp_path):
    """A retain view that holds a forget image is an error before any training."""
    from nmu import flips, views
    from nmu.unlearn import loaders

    fs = flips.load_flipset("uniform_r05_s0")
    retain = flips.retain_ids(0.05, 0)[:8] + [fs.forget_ids[0]]
    views.ensure_view("m07-dirty-retain", retain, None, val_view="val")
    data = loaders.UnlearnData(
        retain_view="m07-dirty-retain", forget_view="forget_bad_uniform_r05_s0",
        train_view="uniform_r05_s0", imgsz=320,
    )  # fmt: skip
    with pytest.raises(ValueError, match="forget"):
        loaders.make_loaders(None, seed=0, data=data, workers=0)
