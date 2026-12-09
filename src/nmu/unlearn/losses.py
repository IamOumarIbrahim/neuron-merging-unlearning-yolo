"""Detection losses for unlearning (spec Section 9.3).

``DetLoss`` wraps the Ultralytics ``v8DetectionLoss`` (8.4.226) and exposes its
anchor assignment, so a method can act on the class outputs of the anchors that
the task-aligned assigner matches to the (bad-labelled) forget boxes.

Units follow Ultralytics. Each term is normalised by the batch's target-score
sum and multiplied by its gain (box 7.5, cls 0.5, dfl 1.5). ``yolo`` and
``forget`` are then multiplied by the batch size, as Ultralytics does before
``backward``, so a learning rate means the same step size here as in the
Ultralytics trainer (FT). The KL terms are plain means; the training loops scale
them by the batch size too.

Rules from the spec:

* Boxes in forget images are correct: box and DFL losses on forget images are the
  ordinary losses.
* Background anchors of forget images have correct targets (no object): they get
  the ordinary class BCE.
* At positive anchors only the bad class's logit is pushed down, with the bounded
  negative-label term ``softplus(z_bad) = -log(1 - sigmoid(z_bad))``. The other
  classes get no class loss there, because the true class is unknown.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from nmu.eval import run


@dataclass
class Assignment:
    """The task-aligned assignment of one batch, and the raw outputs it was made from.

    Shapes: B images, A anchors, ``nc`` classes, ``reg_max`` DFL bins per side.
    """

    fg_mask: torch.Tensor  # (B, A) bool: positive anchors
    target_scores: torch.Tensor  # (B, A, nc) soft class targets, 0 on background
    assigned_cls: torch.Tensor  # (B, A) long: class of the matched box, -1 on background
    pred_scores_logits: torch.Tensor  # (B, A, nc) class logits, in the graph
    pred_distri: torch.Tensor  # (B, A, 4 * reg_max) DFL logits, in the graph
    pred_bboxes: torch.Tensor  # (B, A, 4) decoded boxes, grid units
    target_bboxes: torch.Tensor  # (B, A, 4) matched boxes, grid units
    anchor_points: torch.Tensor  # (A, 2) grid units
    stride_tensor: torch.Tensor  # (A, 1)
    imgsz: torch.Tensor  # (2,) input height and width in pixels
    norm: torch.Tensor  # scalar: target-score sum, at least 1 (the Ultralytics normaliser)


def parse_preds(preds) -> dict[str, torch.Tensor]:
    """The raw head outputs: train mode gives the dict, eval mode a (decoded, dict) tuple."""
    if isinstance(preds, (tuple, list)):
        preds = preds[1]
    if not isinstance(preds, dict) or "scores" not in preds:
        raise TypeError("Expected the Detect head's raw outputs (a dict with 'boxes', 'scores').")
    return preds


def forget_cls_loss(
    logits: torch.Tensor, fg_mask: torch.Tensor, assigned_cls: torch.Tensor, norm: torch.Tensor
) -> torch.Tensor:
    """Class term of ``L_forget``, normalised like Ultralytics (by ``norm``).

    Background anchors: ordinary BCE with target 0 on every class. Positive anchors:
    ``softplus(z_bad)`` on the assigned (bad) class only, nothing on the other classes.
    """
    logits = logits.float()
    fg = fg_mask.bool()
    background = F.binary_cross_entropy_with_logits(logits, torch.zeros_like(logits), reduction="none")
    background = torch.where(fg[..., None], 0.0, background).sum()
    z_bad = logits.gather(-1, assigned_cls.clamp(min=0).long()[..., None])[..., 0]
    negative = torch.where(fg, F.softplus(z_bad), 0.0).sum()
    return (background + negative) / norm


def _masked_mean(per_anchor: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    if mask is None:
        return per_anchor.mean()
    m = mask.to(per_anchor.dtype)
    return (per_anchor * m).sum() / m.sum().clamp(min=1)


def kl_cls(
    t_logits: torch.Tensor, s_logits: torch.Tensor, mask: torch.Tensor | None = None, T: float = 4.0
) -> torch.Tensor:
    """Binary KL(teacher || student) per class between ``sigmoid(logit / T)``.

    Summed over the classes, averaged over the anchors in ``mask`` (all anchors when
    ``mask`` is None). 0 when no anchor is in the mask.
    """
    t = t_logits.float() / T
    s = s_logits.float() / T
    p = torch.sigmoid(t)
    kl = p * (F.logsigmoid(t) - F.logsigmoid(s)) + (1 - p) * (F.logsigmoid(-t) - F.logsigmoid(-s))
    return _masked_mean(kl.sum(-1), mask)


def kl_box(
    t_distri: torch.Tensor, s_distri: torch.Tensor, mask: torch.Tensor | None = None
) -> torch.Tensor:
    """KL(teacher || student) between the DFL bin distributions (softmax) of each box side.

    Averaged over the 4 sides and the anchors in ``mask`` (all anchors when None).
    """
    b, a, c = t_distri.shape
    lt = F.log_softmax(t_distri.float().view(b, a, 4, c // 4), -1)
    ls = F.log_softmax(s_distri.float().view(b, a, 4, c // 4), -1)
    kl = (lt.exp() * (lt - ls)).sum(-1).mean(-1)  # (B, A)
    return _masked_mean(kl, mask)


class DetLoss:
    """The Ultralytics detection loss of ``model``, with the assignment exposed.

    Build it after the model is on its final device. The model itself is not changed.
    """

    def __init__(self, model: torch.nn.Module):
        run.ultralytics_ready()
        from ultralytics.utils.loss import v8DetectionLoss

        head = model.model[-1]
        if getattr(head, "end2end", False) or getattr(head, "one2one_cv2", None) is not None:
            raise NotImplementedError("End-to-end heads (for example YOLO26) are not supported.")
        had_args = "args" in model.__dict__
        old = model.__dict__.get("args")
        model.args = SimpleNamespace(**run.LOSS_GAINS)  # the criterion reads its gains here
        try:
            self.criterion = v8DetectionLoss(model)
        finally:
            if had_args:
                model.args = old
            else:
                del model.args
        if not self.criterion.use_dfl or self.criterion.class_weights is not None:
            raise NotImplementedError("Only the DFL head without class weights is supported.")
        self.nc = self.criterion.nc
        self.reg_max = self.criterion.reg_max
        self.hyp = self.criterion.hyp

    # --- assignment ---------------------------------------------------------------------

    def assign(self, preds, batch: dict) -> Assignment:
        """Task-aligned assignment of a batch, as in ``get_assigned_targets_and_loss``.

        ``batch`` holds ``batch_idx`` (N,), ``cls`` (N,) or (N, 1) and ``bboxes``
        (N, 4) normalised ``x y w h`` relative to the input images.
        """
        from ultralytics.utils.tal import make_anchors

        c = self.criterion
        preds = parse_preds(preds)
        pred_distri = preds["boxes"].permute(0, 2, 1).contiguous().float()
        pred_scores = preds["scores"].permute(0, 2, 1).contiguous().float()
        anchor_points, stride_tensor = make_anchors(preds["feats"], c.stride, 0.5)
        n = pred_scores.shape[0]
        imgsz = torch.tensor(preds["feats"][0].shape[2:], device=c.device, dtype=torch.float32)
        imgsz = imgsz * c.stride[0]
        dev = c.device
        targets = torch.cat(
            (
                batch["batch_idx"].view(-1, 1).to(dev).float(),
                batch["cls"].view(-1, 1).to(dev).float(),
                batch["bboxes"].view(-1, 4).to(dev).float(),
            ),
            1,
        )
        targets = c.preprocess(targets, n, scale_tensor=imgsz[[1, 0, 1, 0]])
        gt_labels, gt_bboxes = targets.split((1, 4), 2)
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)
        pred_bboxes = c.bbox_decode(anchor_points, pred_distri)
        target_labels, target_bboxes, target_scores, fg_mask, _ = c.assigner(
            pred_scores.detach().sigmoid(),
            (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels,
            gt_bboxes,
            mask_gt,
        )
        fg_mask = fg_mask.bool()
        return Assignment(
            fg_mask=fg_mask,
            target_scores=target_scores,
            assigned_cls=torch.where(fg_mask, target_labels.long(), -1),
            pred_scores_logits=pred_scores,
            pred_distri=pred_distri,
            pred_bboxes=pred_bboxes,
            target_bboxes=target_bboxes / stride_tensor,
            anchor_points=anchor_points,
            stride_tensor=stride_tensor,
            imgsz=imgsz,
            norm=target_scores.sum().clamp(min=1),
        )

    # --- loss terms ---------------------------------------------------------------------

    def box_terms(self, a: Assignment) -> tuple[torch.Tensor, torch.Tensor]:
        """Ordinary CIoU and DFL losses (Ultralytics ``BboxLoss``), normalised, no gain."""
        return self.criterion.bbox_loss(
            a.pred_distri, a.pred_bboxes, a.anchor_points, a.target_bboxes, a.target_scores,
            a.norm, a.fg_mask, a.imgsz, a.stride_tensor,
        )  # fmt: skip

    def _gained(self, box, cls, dfl) -> dict[str, torch.Tensor]:
        return {"box": box * self.hyp.box, "cls": cls * self.hyp.cls, "dfl": dfl * self.hyp.dfl}

    def yolo_parts(self, preds, batch: dict, a: Assignment | None = None) -> dict:
        """Box, class and DFL terms of the YOLO loss with their gains (not times batch size)."""
        a = a or self.assign(preds, batch)
        cls = self.criterion.bce(a.pred_scores_logits, a.target_scores).sum() / a.norm
        box, dfl = self.box_terms(a)
        return self._gained(box, cls, dfl)

    def forget_parts(self, preds, batch: dict, a: Assignment | None = None) -> dict:
        """Terms of ``L_forget`` (NegGrad+): ordinary box and DFL, the forget class term."""
        a = a or self.assign(preds, batch)
        cls = forget_cls_loss(a.pred_scores_logits, a.fg_mask, a.assigned_cls, a.norm)
        box, dfl = self.box_terms(a)
        return self._gained(box, cls, dfl)

    def yolo(self, preds, batch: dict, a: Assignment | None = None) -> torch.Tensor:
        """The Ultralytics detection loss: (box + cls + dfl) times the batch size."""
        n = parse_preds(preds)["scores"].shape[0]
        return sum(self.yolo_parts(preds, batch, a).values()) * n

    def forget(self, preds, batch: dict, a: Assignment | None = None) -> torch.Tensor:
        """``L_forget`` of NegGrad+, in the same units as ``yolo``."""
        n = parse_preds(preds)["scores"].shape[0]
        return sum(self.forget_parts(preds, batch, a).values()) * n
