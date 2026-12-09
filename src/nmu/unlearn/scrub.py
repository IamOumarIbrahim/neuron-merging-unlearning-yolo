"""SCRUB for detection (spec Section 9.3, after Kurmanji et al., U1).

Teacher: the original model, frozen, in eval mode. Student: a copy, trained.
Each epoch:

* during the first ``m`` epochs, first one max pass over the forget loader with
  the loss ``-KL_cls(teacher, student)`` at the positive anchors only (the anchors
  the assigner matches to the bad-labelled forget boxes, from the student's own
  predictions, as in Ultralytics training);
* then one min pass over the retain loader with
  ``KL_cls + KL_box + L_yolo`` (KL terms over all anchors).

``KL_cls`` is the binary KL per class at temperature ``T`` summed over classes,
``KL_box`` the KL between the DFL bin distributions. Box outputs are never pushed
away from the teacher. The max loss is unbounded below. Gradient clipping, the
falling learning rate and the cap of ``m`` max epochs keep it finite, and a
non-finite loss stops the run with an error.
"""

from __future__ import annotations

import torch
from torch import nn

from nmu.unlearn import common, loaders
from nmu.unlearn.losses import DetLoss, kl_box, kl_cls, parse_preds

DEFAULTS = {"lr": 1e-3, "T": 4.0}
REQUIRED = ("m", "epochs")


def _teacher_outputs(teacher: nn.Module, img: torch.Tensor, stepper) -> tuple:
    """Teacher class logits (B, A, nc) and DFL logits (B, A, 4 * reg_max)."""
    with torch.no_grad(), stepper.autocast():
        preds = parse_preds(teacher(img))
    return (
        preds["scores"].permute(0, 2, 1).float(),
        preds["boxes"].permute(0, 2, 1).float(),
    )


def run(model: nn.Module, hp: dict, job: common.Job) -> tuple[nn.Module, dict]:
    m, epochs, T = int(hp["m"]), int(hp["epochs"]), float(hp["T"])
    if m < 0 or epochs < 1 or T <= 0:
        raise ValueError(f"SCRUB needs m >= 0, epochs >= 1 and T > 0, got {hp}.")
    common.seed_all(job.seed)
    teacher = common.frozen_copy(model)
    net = common.editable_copy(model)
    retain, forget = loaders.make_loaders(
        None, job.seed, job.batch, data=job.data, workers=job.workers
    )
    det = DetLoss(net)
    max_epochs = min(m, epochs)
    total = epochs * len(retain) + max_epochs * len(forget)
    stepper = common.Stepper(net, hp["lr"], total, amp=job.amp)
    log = []
    for epoch in range(epochs):
        if epoch < max_epochs:
            for fb in forget:
                fb = common.to_device(fb)
                with stepper.autocast():
                    preds = net(fb["img"])
                a = det.assign(preds, fb)
                t_cls, _ = _teacher_outputs(teacher, fb["img"], stepper)
                n = len(fb["img"])
                loss = -kl_cls(t_cls, a.pred_scores_logits, a.fg_mask, T) * n
                value = stepper.backward(loss, "SCRUB max loss")
                lr = stepper.step()
                log.append({"epoch": epoch, "phase": "max", "loss": value, "lr": lr,
                            "positives": int(a.fg_mask.sum())})  # fmt: skip
        for rb in retain:
            rb = common.to_device(rb)
            with stepper.autocast():
                preds = net(rb["img"])
            a = det.assign(preds, rb)
            t_cls, t_box = _teacher_outputs(teacher, rb["img"], stepper)
            n = len(rb["img"])
            k_cls = kl_cls(t_cls, a.pred_scores_logits, None, T)
            k_box = kl_box(t_box, a.pred_distri, None)
            yolo = det.yolo(preds, rb, a)
            value = stepper.backward((k_cls + k_box) * n + yolo, "SCRUB min loss")
            lr = stepper.step()
            log.append({"epoch": epoch, "phase": "min", "loss": value, "lr": lr,
                        "kl_cls": float(k_cls.detach()) * n, "kl_box": float(k_box.detach()) * n,
                        "yolo": float(yolo.detach())})  # fmt: skip
    return net, {"steps": stepper.done, "loss_log": log}
