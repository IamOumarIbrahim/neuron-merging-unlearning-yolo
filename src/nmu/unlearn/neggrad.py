"""NegGrad+ for detection (spec Section 9.3, after Kurmanji et al., U1).

Each step: ``alpha * L_yolo(retain batch) + (1 - alpha) * L_forget(forget batch)``.
``L_forget`` keeps the ordinary box and DFL losses and the ordinary class BCE on
background anchors. At the anchors the assigner matches to forget boxes it only
pushes the bad class's logit down, with the bounded term ``softplus(z_bad)``.
Plain gradient ascent on the BCE would push the other 19 classes up instead.

One epoch is one pass over the retain loader. A forget batch is drawn alongside
each retain batch, cycling through the forget set.
"""

from __future__ import annotations

from torch import nn

from nmu.unlearn import common, loaders
from nmu.unlearn.losses import DetLoss

DEFAULTS = {"lr": 1e-3}
REQUIRED = ("alpha", "epochs")


def run(model: nn.Module, hp: dict, job: common.Job) -> tuple[nn.Module, dict]:
    alpha, epochs = float(hp["alpha"]), int(hp["epochs"])
    if not 0.0 <= alpha <= 1.0 or epochs < 1:
        raise ValueError(f"NegGrad+ needs 0 <= alpha <= 1 and epochs >= 1, got {hp}.")
    common.seed_all(job.seed)
    net = common.editable_copy(model)
    retain, forget = loaders.make_loaders(
        None, job.seed, job.batch, data=job.data, workers=job.workers
    )
    det = DetLoss(net)
    stepper = common.Stepper(net, hp["lr"], epochs * len(retain), amp=job.amp)
    forget_batches = loaders.cycle(forget)
    log = []
    for epoch in range(epochs):
        for rb in retain:
            rb = common.to_device(rb)
            with stepper.autocast():
                preds = net(rb["img"])
            l_retain = stepper.backward(alpha * det.yolo(preds, rb), "retain loss")
            fb = common.to_device(next(forget_batches))
            with stepper.autocast():
                preds = net(fb["img"])
            l_forget = stepper.backward((1 - alpha) * det.forget(preds, fb), "forget loss")
            lr = stepper.step()
            log.append({"epoch": epoch, "phase": "step", "loss": l_retain + l_forget,
                        "retain": l_retain, "forget": l_forget, "lr": lr})  # fmt: skip
    return net, {"steps": stepper.done, "loss_log": log}
