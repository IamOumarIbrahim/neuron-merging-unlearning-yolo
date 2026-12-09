"""Model runners: they get the arrays that ``nmu.eval.core`` turns into numbers.

Rules shared by every runner:

* The given model is never changed. Each runner works on a deep copy in FP32 and
  eval mode, so BatchNorm statistics never move and the caller's mode, device and
  ``requires_grad`` flags stay as they were.
* Images are read with OpenCV (EXIF orientation ignored, like the VOC labels),
  letterboxed with Ultralytics ``LetterBox(new_shape=640, auto=False)``, and fed in
  a fixed order. No augmentation anywhere. cuDNN runs in deterministic mode.
* Raw predictions are the detection head's decoded output before NMS: for every
  anchor point a box (``x1 y1 x2 y2`` in letterboxed input pixels) and the
  ``nc`` sigmoid class scores. Ground-truth boxes are mapped into the same frame
  with ``gt_to_letterbox``.
"""

from __future__ import annotations

import contextlib
import math
import tempfile
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from nmu import paths
from nmu.data import voc

IMGSZ = 640
# Ultralytics validation settings of spec Section 11 (``rect`` is what ``YOLO.val`` uses).
VAL_SETTINGS = {"imgsz": IMGSZ, "conf": 0.001, "iou": 0.7, "plots": False, "rect": True}
# Loss gains of the training recipe (Ultralytics defaults), fixed so losses compare across models.
LOSS_GAINS = {"box": 7.5, "cls": 0.5, "dfl": 1.5}
WORKERS = 4  # image-loading processes; the training queue also needs the CPU


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


_READY = False


def ultralytics_ready() -> None:
    """``paths.setup_ultralytics()`` once per process.

    It rewrites the settings file each time, so it must not run per image (and never
    from several image-loading processes at once).
    """
    global _READY
    if not _READY:
        paths.setup_ultralytics()
        _READY = True


def device() -> torch.device:
    return torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")


def as_module(model) -> torch.nn.Module:
    """The detection ``nn.Module`` behind a ``.pt`` path, a ``YOLO`` object or a module.

    A module is returned as it is (not copied). A path is loaded in FP32 on the CPU.
    """
    if isinstance(model, (str, Path)):
        path = Path(model)
        if not path.is_file():
            raise FileNotFoundError(f"No model file {path}.")
        ultralytics_ready()
        from ultralytics.nn.tasks import load_checkpoint

        return load_checkpoint(path)[0]
    ultralytics_ready()
    from ultralytics.engine.model import Model

    if isinstance(model, Model):  # an Ultralytics YOLO wrapper (itself an nn.Module)
        return model.model
    if isinstance(model, torch.nn.Module):
        return model
    raise TypeError(f"Expected a .pt path or an nn.Module, got {type(model).__name__}.")


def _detect_head(net: torch.nn.Module):
    head = net.model[-1]
    if getattr(head, "end2end", False):
        raise NotImplementedError("End-to-end heads (for example YOLO26) are not supported.")
    return head


@contextlib.contextmanager
def deterministic():
    """Repeatable, batch-independent GPU numbers for the duration of the block.

    cuDNN runs deterministic algorithms without autotuning, and convolutions and
    matrix products run in full FP32 ("ieee") instead of TF32. With TF32 the raw
    boxes of one image moved by up to 0.08 pixels when only the batch size changed.
    """
    cudnn = torch.backends.cudnn
    old = cudnn.benchmark, cudnn.deterministic
    old_conv = cudnn.conv.fp32_precision
    old_mm = torch.backends.cuda.matmul.fp32_precision
    cudnn.benchmark, cudnn.deterministic = False, True
    cudnn.conv.fp32_precision = "ieee"
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    try:
        yield
    finally:
        cudnn.benchmark, cudnn.deterministic = old
        cudnn.conv.fp32_precision = old_conv
        torch.backends.cuda.matmul.fp32_precision = old_mm


@contextlib.contextmanager
def working_copy(model, dev: torch.device | None = None):
    """A frozen FP32 eval-mode copy of ``model`` on ``dev``. The original is untouched."""
    net = deepcopy(as_module(model)).float().eval().to(dev or device())
    for p in net.parameters():
        p.requires_grad_(False)
    with deterministic():
        yield net


# ---------------------------------------------------------------------------
# Letterbox and the ground-truth transform
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Letterbox:
    """How one image was letterboxed: original size, scale and padding (left, top)."""

    h0: int
    w0: int
    r: float
    left: int
    top: int
    imgsz: int = IMGSZ


LETTERBOX: dict = {}  # one Ultralytics LetterBox per image size


def _ultra_letterbox(imgsz: int):
    lb = LETTERBOX.get(imgsz)
    if lb is None:
        ultralytics_ready()
        from ultralytics.data.augment import LetterBox

        lb = LETTERBOX[imgsz] = LetterBox(new_shape=imgsz, auto=False)
    return lb


def letterbox_params(h0: int, w0: int, imgsz: int = IMGSZ) -> Letterbox:
    """Scale and padding that Ultralytics' ``LetterBox(new_shape=imgsz, auto=False)`` uses."""
    shape_only = np.broadcast_to(np.uint8(0), (int(h0), int(w0), 3))  # no memory
    p = _ultra_letterbox(imgsz).get_params({"img": shape_only})
    return Letterbox(int(h0), int(w0), float(p["ratio"][0]), int(p["left"]), int(p["top"]), imgsz)


def _read_image(image_id: str) -> np.ndarray:
    import cv2

    path = voc.image_path(image_id)
    img = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if img is None:
        raise FileNotFoundError(f"Cannot read the image {path}.")
    return img


def load_letterboxed(image_id: str, imgsz: int = IMGSZ) -> tuple[np.ndarray, Letterbox]:
    """The image as a (3, imgsz, imgsz) RGB uint8 array, and its ``Letterbox``."""
    img = _read_image(image_id)
    lb = letterbox_params(img.shape[0], img.shape[1], imgsz)
    out = _ultra_letterbox(imgsz)(image=img)
    return np.ascontiguousarray(out.transpose(2, 0, 1)[::-1]), lb


def image_letterbox(image_id: str, imgsz: int = IMGSZ) -> Letterbox:
    """The ``Letterbox`` of an image from its file header (the pixels are not decoded)."""
    from PIL import Image

    with Image.open(voc.image_path(image_id)) as im:
        w0, h0 = im.size
    return letterbox_params(h0, w0, imgsz)


def gt_to_letterbox(xywhn: np.ndarray, lb: Letterbox) -> np.ndarray:
    """Normalised ``x y w h`` boxes of the original image -> ``x1 y1 x2 y2`` letterboxed pixels."""
    b = np.asarray(xywhn, dtype=np.float64).reshape(-1, 4)
    x, y, w, h = b[:, 0] * lb.w0, b[:, 1] * lb.h0, b[:, 2] * lb.w0, b[:, 3] * lb.h0
    xyxy = np.stack([x - w / 2, y - h / 2, x + w / 2, y + h / 2], axis=1)
    return xyxy * lb.r + np.array([lb.left, lb.top, lb.left, lb.top])


def letterbox_to_original(xyxy: np.ndarray, lb: Letterbox) -> np.ndarray:
    """``x1 y1 x2 y2`` letterboxed pixels -> pixels of the original image."""
    b = np.asarray(xyxy, dtype=np.float64).reshape(-1, 4)
    return (b - np.array([lb.left, lb.top, lb.left, lb.top])) / lb.r


# ---------------------------------------------------------------------------
# Batches of letterboxed images
# ---------------------------------------------------------------------------


class _Images(torch.utils.data.Dataset):
    def __init__(self, image_ids: list[str], imgsz: int):
        self.ids, self.imgsz = list(image_ids), imgsz

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, i: int):
        img, lb = load_letterboxed(self.ids[i], self.imgsz)
        return torch.from_numpy(img), lb.h0, lb.w0


def _batches(image_ids: list[str], batch: int, imgsz: int = IMGSZ):
    """Yield (first index, uint8 images (B, 3, imgsz, imgsz), letterboxes) in a fixed order."""
    if batch < 1:
        raise ValueError("batch must be at least 1.")
    workers = min(WORKERS, math.ceil(len(image_ids) / batch) - 1) if image_ids else 0
    loader = torch.utils.data.DataLoader(
        _Images(image_ids, imgsz), batch_size=batch, shuffle=False, num_workers=max(workers, 0)
    )
    start = 0
    for x, h0, w0 in loader:
        lbs = [letterbox_params(int(h), int(w), imgsz) for h, w in zip(h0, w0, strict=True)]
        yield start, x, lbs
        start += len(x)


# ---------------------------------------------------------------------------
# Raw predictions
# ---------------------------------------------------------------------------


def raw_predictions(
    model, image_ids: list[str], batch: int = 32, imgsz: int = IMGSZ
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Per image: raw boxes (A, 4) ``x1 y1 x2 y2`` in letterboxed pixels and scores (A, nc).

    A is the number of anchor points (8400 at 640 x 640). Both arrays are float32.
    Map ground truth into the same frame with ``image_letterbox`` and ``gt_to_letterbox``
    (with the same ``imgsz``; every metric of spec Section 11 uses 640).
    Memory: about 0.8 MB per image, so call it on chunks of a large image list.
    """
    ultralytics_ready()
    from ultralytics.utils.ops import xywh2xyxy

    dev = device()
    out: list[tuple[np.ndarray, np.ndarray]] = []
    with working_copy(model, dev) as net:
        nc = _detect_head(net).nc
        for _, x, _ in _batches(list(image_ids), batch, imgsz):
            with torch.inference_mode():
                y = net(x.to(dev).float() / 255)
            y = (y[0] if isinstance(y, (tuple, list)) else y).float().transpose(1, 2)
            boxes = xywh2xyxy(y[..., :4]).contiguous().cpu().numpy()
            scores = y[..., 4 : 4 + nc].contiguous().cpu().numpy()
            out.extend((boxes[k].copy(), scores[k].copy()) for k in range(len(x)))
    return out


# ---------------------------------------------------------------------------
# Per-image training loss
# ---------------------------------------------------------------------------


def view_image_ids(view_id: str) -> list[str]:
    """Sorted image IDs of a view."""
    folder = paths.views_dir() / view_id / "images"
    if not folder.is_dir():
        raise FileNotFoundError(f"View {view_id} does not exist ({folder}).")
    return sorted(p.stem for p in folder.iterdir() if p.suffix == ".jpg")


def view_labels(view_id: str, image_id: str) -> np.ndarray:
    """Labels of one image in a view: float64 (n, 5), columns class x y w h (normalised)."""
    text = (paths.views_dir() / view_id / "labels" / f"{image_id}.txt").read_text().split()
    return np.array(text, dtype=np.float64).reshape(-1, 5)


def _loss_targets(labels: list[np.ndarray], lbs: list[Letterbox], dev: torch.device) -> dict:
    """Labels of a batch of images as an Ultralytics loss batch (boxes normalised to the letterbox)."""
    rows = []
    for k, (lab, lb) in enumerate(zip(labels, lbs, strict=True)):
        xyxy = gt_to_letterbox(lab[:, 1:], lb)
        xywhn = np.c_[(xyxy[:, :2] + xyxy[:, 2:]) / 2, xyxy[:, 2:] - xyxy[:, :2]] / lb.imgsz
        rows.append(np.c_[np.full(len(lab), k), lab[:, :1], xywhn])
    t = torch.as_tensor(np.concatenate(rows).reshape(-1, 6), dtype=torch.float32, device=dev)
    return {"batch_idx": t[:, 0], "cls": t[:, 1], "bboxes": t[:, 2:]}


def _batch_losses(criterion, preds: dict, targets: dict) -> torch.Tensor:
    """Per-image loss of a batch: Ultralytics ``v8DetectionLoss``, but each image normalised
    by its own target-score sum, as if it were alone.

    The body follows ``v8DetectionLoss.get_assigned_targets_and_loss`` (Ultralytics
    8.4.226). The task-aligned assignment works per image, so one batched call gives
    each image's own targets. The sums run over dense (image, anchor) arrays, never
    with atomic adds, so the result is repeatable bit for bit.
    """
    from ultralytics.utils.metrics import bbox_iou
    from ultralytics.utils.tal import bbox2dist, make_anchors

    pred_distri = preds["boxes"].permute(0, 2, 1).contiguous()
    pred_scores = preds["scores"].permute(0, 2, 1).contiguous()
    anchor_points, stride_tensor = make_anchors(preds["feats"], criterion.stride, 0.5)
    dtype, n = pred_scores.dtype, pred_scores.shape[0]
    imgsz = torch.tensor(preds["feats"][0].shape[2:], device=criterion.device, dtype=dtype)
    imgsz = imgsz * criterion.stride[0]
    gt = torch.cat((targets["batch_idx"][:, None], targets["cls"][:, None], targets["bboxes"]), 1)
    gt = criterion.preprocess(gt, n, scale_tensor=imgsz[[1, 0, 1, 0]])
    gt_labels, gt_bboxes = gt.split((1, 4), 2)
    mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)
    pred_bboxes = criterion.bbox_decode(anchor_points, pred_distri)
    _, target_bboxes, target_scores, fg_mask, _ = criterion.assigner(
        pred_scores.detach().sigmoid(),
        (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
        anchor_points * stride_tensor,
        gt_labels,
        gt_bboxes,
        mask_gt,
    )
    score_sum = target_scores.sum((1, 2)).clamp(min=1)  # per image
    cls = criterion.bce(pred_scores, target_scores.to(dtype)).sum((1, 2)) / score_sum
    target_bboxes = target_bboxes / stride_tensor
    weight = target_scores.sum(-1)  # (n, anchors)
    iou = bbox_iou(pred_bboxes, target_bboxes, xywh=False, CIoU=True).squeeze(-1)
    box = torch.where(fg_mask, (1.0 - iou) * weight, 0.0).sum(1) / score_sum
    dfl_loss = criterion.bbox_loss.dfl_loss
    target_ltrb = bbox2dist(anchor_points, target_bboxes, dfl_loss.reg_max - 1)
    dfl = dfl_loss(pred_distri.reshape(-1, dfl_loss.reg_max), target_ltrb.reshape(-1, 4))
    dfl = torch.where(fg_mask, dfl.view(n, -1) * weight, 0.0).sum(1) / score_sum
    hyp = criterion.hyp
    return box * hyp.box + cls * hyp.cls + dfl * hyp.dfl


def per_image_losses(model, view_id: str, batch: int = 32) -> np.ndarray:
    """YOLO training loss (box + class + DFL, with the recipe gains) of each image of a view.

    Images in ``view_image_ids`` order, the view's own labels, letterbox only, the
    model in eval mode. Each value equals the Ultralytics loss of that image alone.
    """
    ultralytics_ready()
    from ultralytics.utils.loss import v8DetectionLoss

    ids = view_image_ids(view_id)
    labels = [view_labels(view_id, i) for i in ids]
    dev = device()
    losses = np.empty(len(ids), dtype=np.float64)
    with working_copy(model, dev) as net:
        _detect_head(net)
        net.args = SimpleNamespace(**LOSS_GAINS)  # the copy only
        criterion = v8DetectionLoss(net)
        if not criterion.use_dfl or criterion.class_weights is not None:
            raise NotImplementedError("Only the DFL head without class weights is supported.")
        for start, x, lbs in _batches(ids, batch):
            with torch.no_grad():
                _, preds = net(x.to(dev).float() / 255)
                targets = _loss_targets(labels[start : start + len(lbs)], lbs, dev)
                out = _batch_losses(criterion, preds, targets)
            losses[start : start + len(lbs)] = out.double().cpu().numpy()
    return losses


# ---------------------------------------------------------------------------
# Ultralytics validation with per-image statistics
# ---------------------------------------------------------------------------


def _stats_validator_class():
    from ultralytics.models.yolo.detect import DetectionValidator

    class StatsValidator(DetectionValidator):
        """The stock validator that also keeps its per-image matching statistics."""

        def init_metrics(self, model):
            super().init_metrics(model)
            self.image_ids: list[str] = []
            self.kept_stats: dict[str, list] | None = None

        def update_metrics(self, preds, batch):
            self.image_ids.extend(Path(f).stem for f in batch["im_file"][: len(preds)])
            super().update_metrics(preds, batch)

        def get_stats(self):
            self.kept_stats = {k: list(v) for k, v in self.metrics.stats.items()}
            return super().get_stats()

    return StatsValidator


def write_stats(path: Path, image_ids, tp, conf, pred_cls, target_cls) -> None:
    """Save per-image validator statistics (lists, one item per image) as one ``.npz``.

    Arrays: ``image_ids``; ``tp`` (N, 10) bool, ``conf``, ``pred_cls`` for all N
    predictions; ``target_cls`` for all M targets; ``pred_off`` and ``target_off``
    (n_images + 1) give each image's slice.
    """
    n_pred = [len(c) for c in conf]
    n_tgt = [len(t) for t in target_cls]
    if not (len(image_ids) == len(tp) == len(conf) == len(pred_cls) == len(target_cls)):
        raise ValueError("image_ids, tp, conf, pred_cls and target_cls need one item per image.")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        image_ids=np.array(list(image_ids), dtype=str),
        tp=np.concatenate([np.asarray(t, dtype=bool).reshape(-1, 10) for t in tp]),
        conf=np.concatenate([np.asarray(c, dtype=np.float32) for c in conf]),
        pred_cls=np.concatenate([np.asarray(c, dtype=np.float32) for c in pred_cls]),
        target_cls=np.concatenate([np.asarray(c, dtype=np.float32) for c in target_cls]),
        pred_off=np.r_[0, np.cumsum(n_pred)].astype(np.int64),
        target_off=np.r_[0, np.cumsum(n_tgt)].astype(np.int64),
    )


def ultra_val(model, view_id: str, save_stats: Path | None = None, batch: int = 32) -> dict:
    """Ultralytics validation of ``model`` on a view (spec Section 11 settings).

    Returns ``map`` (mAP50-95), ``map50``, ``ap_<class>`` and ``ap50_<class>`` (NaN
    for a class without boxes in the view), ``images`` and ``instances``. With
    ``save_stats``, also writes the validator's per-image statistics (``write_stats``).
    """
    data = paths.views_dir() / f"{view_id}.yaml"
    if not data.is_file():
        raise FileNotFoundError(f"View {view_id} has no dataset file {data}.")
    ultralytics_ready()
    net = as_module(model)
    args = dict(
        task="detect", mode="val", data=str(data), split="val", batch=batch, workers=WORKERS,
        device=0 if torch.cuda.is_available() else "cpu", verbose=False, **VAL_SETTINGS,
    )  # fmt: skip
    with tempfile.TemporaryDirectory() as tmp, deterministic():
        validator = _stats_validator_class()(args=args, save_dir=Path(tmp))
        validator(model=net)  # the validator validates a deep copy
    box = validator.metrics.box
    stats = validator.kept_stats
    out = {
        "map": float(box.map),
        "map50": float(box.map50),
        "images": int(validator.seen),
        "instances": int(sum(len(t) for t in stats["target_cls"])),
    }
    present = {int(c): i for i, c in enumerate(box.ap_class_index)}
    for c, name in enumerate(voc.CLASS_NAMES):
        i = present.get(c)
        out[f"ap_{name}"] = float(box.all_ap[i].mean()) if i is not None else float("nan")
        out[f"ap50_{name}"] = float(box.all_ap[i, 0]) if i is not None else float("nan")
    if save_stats is not None:
        write_stats(
            save_stats, validator.image_ids, stats["tp"], stats["conf"], stats["pred_cls"],
            stats["target_cls"],
        )  # fmt: skip
    return out


def _gather(off: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Row indices of the images ``idx`` (in that order) from per-image offsets ``off``."""
    starts = off[idx]
    lens = off[idx + 1] - starts
    total = int(lens.sum())
    if total == 0:
        return np.zeros(0, dtype=np.int64)
    first = np.cumsum(lens) - lens  # where each image starts in the output
    return np.repeat(starts - first, lens) + np.arange(total)


def bootstrap_map(
    stats_npz: Path, n: int = 1000, seed: int = 0, image_idx: np.ndarray | None = None
) -> np.ndarray:
    """mAP50-95 recomputed with Ultralytics' ``ap_per_class`` on sets of images.

    Without ``image_idx``: ``n`` resamples of all images with replacement
    (``numpy.random.default_rng(seed)``), one value each. With ``image_idx``: a
    1-D array gives one value for those images (``np.arange(n_images)`` gives the
    full-sample value), a 2-D array gives one value per row. Image indices follow
    the saved ``image_ids``. A set without targets gives 0.0, as in Ultralytics.
    """
    ultralytics_ready()
    from ultralytics.utils.metrics import ap_per_class

    with np.load(stats_npz) as f:
        tp, conf, pred_cls, target_cls = f["tp"], f["conf"], f["pred_cls"], f["target_cls"]
        pred_off, target_off = f["pred_off"], f["target_off"]
    n_img = len(pred_off) - 1
    if image_idx is None:
        samples = np.random.default_rng(seed).integers(0, n_img, size=(n, n_img))
    else:
        samples = np.atleast_2d(np.asarray(image_idx, dtype=np.int64))
    out = np.empty(len(samples), dtype=np.float64)
    for k, idx in enumerate(samples):
        p, t = _gather(pred_off, idx), _gather(target_off, idx)
        ap = ap_per_class(tp[p], conf[p], pred_cls[p], target_cls[t])[5]
        out[k] = float(ap.mean()) if len(ap) else 0.0
    return out
