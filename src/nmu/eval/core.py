"""Pure metric functions: numpy arrays in, numbers out (spec Section 11).

Nothing here knows about models, files or Ultralytics. Boxes are ``x1 y1 x2 y2``
in one shared pixel frame. Scores are ``(n, n_classes)`` arrays of sigmoid class
scores. A share over zero rows is ``NaN``, never 0.
"""

from __future__ import annotations

import numpy as np


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU of every box in ``a`` (n, 4) with every box in ``b`` (m, 4), as (n, m) float64.

    Computed in float64, so a ratio that is exactly 0.5 on paper stays 0.5.
    """
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    area_a = (a[:, 2] - a[:, 0]).clip(0) * (a[:, 3] - a[:, 1]).clip(0)
    area_b = (b[:, 2] - b[:, 0]).clip(0) * (b[:, 3] - b[:, 1]).clip(0)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = (rb - lt).clip(0)
    inter = wh[..., 0] * wh[..., 1]
    union = area_a[:, None] + area_b[None, :] - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        iou = np.where(union > 0, inter / union, 0.0)
    return iou


def match_boxes(
    gt_xyxy: np.ndarray,
    pred_xyxy: np.ndarray,
    pred_scores: np.ndarray,
    iou_thr: float = 0.5,
) -> np.ndarray:
    """For each ground-truth box, the index of its matched raw prediction, or -1.

    The candidates of a box are the predictions with IoU >= ``iou_thr``. The match
    is the candidate with the highest top class score (not the highest IoU). Ties
    go to the lower index. Each box is matched on its own: two boxes may share a
    prediction.
    """
    gt = np.asarray(gt_xyxy).reshape(-1, 4)
    pred = np.asarray(pred_xyxy).reshape(-1, 4)
    scores = np.asarray(pred_scores)
    if len(gt) == 0:
        return np.zeros(0, dtype=np.int64)
    if len(pred) == 0:
        return np.full(len(gt), -1, dtype=np.int64)
    if len(scores) != len(pred):
        raise ValueError(f"{len(pred)} boxes but {len(scores)} score rows.")
    candidate = box_iou(gt, pred) >= iou_thr
    top = scores.max(axis=1).astype(np.float64)
    ranked = np.where(candidate, top[None, :], -np.inf)
    best = ranked.argmax(axis=1)
    return np.where(candidate.any(axis=1), best, -1).astype(np.int64)


def preference_share(scores: np.ndarray, cls_a: np.ndarray, cls_b: np.ndarray) -> float:
    """Share of rows where ``scores[i, cls_a[i]] > scores[i, cls_b[i]]`` (ties do not count).

    BLP is ``preference_share(matched scores, bad class, true class)``. ``NaN`` for no rows.
    """
    scores = np.asarray(scores)
    cls_a = np.asarray(cls_a, dtype=np.int64)
    cls_b = np.asarray(cls_b, dtype=np.int64)
    if not (len(scores) == len(cls_a) == len(cls_b)):
        raise ValueError("scores, cls_a and cls_b must have the same number of rows.")
    if len(scores) == 0:
        return float("nan")
    rows = np.arange(len(scores))
    return float(np.mean(scores[rows, cls_a] > scores[rows, cls_b]))


def wrong_share(scores: np.ndarray, cls_true: np.ndarray) -> float:
    """Share of rows where some other class scores strictly higher than the true class.

    ``NaN`` for no rows.
    """
    scores = np.asarray(scores, dtype=np.float64)
    cls_true = np.asarray(cls_true, dtype=np.int64)
    if len(scores) != len(cls_true):
        raise ValueError("scores and cls_true must have the same number of rows.")
    if len(scores) == 0:
        return float("nan")
    rows = np.arange(len(scores))
    true_score = scores[rows, cls_true]
    others = scores.copy()
    others[rows, cls_true] = -np.inf
    return float(np.mean(others.max(axis=1) > true_score))


def auc_from_losses(forget_losses: np.ndarray, control_losses: np.ndarray) -> float:
    """Memorization AUC: ``roc_auc_score(labels, -loss)``, forget images are the positives.

    Lower loss on the forget set gives an AUC above 0.5. ``NaN`` if a set is empty.
    """
    from sklearn.metrics import roc_auc_score

    forget = np.asarray(forget_losses, dtype=np.float64).ravel()
    control = np.asarray(control_losses, dtype=np.float64).ravel()
    if len(forget) == 0 or len(control) == 0:
        return float("nan")
    labels = np.r_[np.ones(len(forget)), np.zeros(len(control))]
    return float(roc_auc_score(labels, -np.r_[forget, control]))


def _image_matches(a: np.ndarray, b: np.ndarray, iou_thr: float) -> int:
    """Greedy one-to-one matches between two detection arrays (n, 6) of one image.

    Pairs need the same class and IoU >= ``iou_thr``. Pairs are taken by falling
    IoU (ties in index order); each box is used at most once.
    """
    if len(a) == 0 or len(b) == 0:
        return 0
    iou = box_iou(a[:, :4], b[:, :4])
    ok = (iou >= iou_thr) & (a[:, 5][:, None] == b[:, 5][None, :])
    ia, ib = np.nonzero(ok)
    order = np.argsort(-iou[ia, ib], kind="stable")
    used_a, used_b = set(), set()
    for k in order:
        i, j = int(ia[k]), int(ib[k])
        if i not in used_a and j not in used_b:
            used_a.add(i)
            used_b.add(j)
    return len(used_a)


def agreement_f1(dets_a: list[np.ndarray], dets_b: list[np.ndarray], iou_thr: float = 0.5) -> float:
    """Mean per-image detection F1 between two models' outputs on the same images.

    Each item is an (n, 6) array ``x1 y1 x2 y2 conf cls`` of one image (after NMS).
    Per image: F1 = 2 * matches / (n_a + n_b), and 1.0 when both are empty.
    ``NaN`` for an empty image list.
    """
    if len(dets_a) != len(dets_b):
        raise ValueError(f"{len(dets_a)} images against {len(dets_b)} images.")
    if len(dets_a) == 0:
        return float("nan")
    f1 = []
    for a, b in zip(dets_a, dets_b, strict=True):
        a = np.asarray(a).reshape(-1, 6)
        b = np.asarray(b).reshape(-1, 6)
        if len(a) + len(b) == 0:
            f1.append(1.0)
        else:
            f1.append(2.0 * _image_matches(a, b, iou_thr) / (len(a) + len(b)))
    return float(np.mean(f1))
