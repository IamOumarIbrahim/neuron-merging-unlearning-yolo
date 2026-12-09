"""The small unlearning case of the M07 tests.

256 training images at 320 px: 224 retain images with clean labels and 32 forget
images with the uniform bad labels of ``uniform_r05_s0``. The original model is
the M04 smoke YOLOv8n fine-tuned for 30 epochs on them (about one minute, once).
After 3 epochs it had barely learned the bad labels (mean bad-class score 0.06
against 0.25 for the true class), so no method could show that it forgets them.
After 30 epochs the bad and true classes score about the same (0.22). Everything
lives under the data root (block ``test_m07`` and views named ``m07-*``).
"""

from pathlib import Path

import pytest

from nmu import paths

BLOCK = "test_m07"
TRAIN, RETAIN, FORGET, VAL = "m07-train", "m07-retain", "m07-forget-bad", "smoke32"
N_FORGET, N_RETAIN, IMGSZ, EPOCHS = 32, 224, 320, 30
ORIGINAL = f"m07-orig-e{EPOCHS}"
FLIP = "uniform_r05_s0"
# Small and quick: the GPU may be training block T at the same time.
KW = {"batch": 16, "workers": 2}


def smoke_path(name: str = "yolov8n") -> Path:
    path = paths.runs_dir() / "smoke" / f"smoke-{name}" / "weights" / "last.pt"
    if not path.is_file():
        pytest.skip("M04 smoke run missing: pixi run python scripts/train.py --smoke")
    return path


def build_views():
    """Build (or keep) the views of the case and return its ``UnlearnData``."""
    from nmu import flips, views
    from nmu import train as nt
    from nmu.data import voc
    from nmu.unlearn.loaders import UnlearnData

    nt.smoke_views()  # builds smoke32, the validation view
    fs = flips.load_flipset(FLIP)
    bad = flips.flip_labels(fs)
    forget = list(fs.forget_ids[:N_FORGET])
    retain = flips.retain_ids(0.05, 0)[:N_RETAIN]
    labels = {i: voc.read_labels(i) for i in retain} | {i: bad[i] for i in forget}
    views.ensure_view(TRAIN, retain + forget, labels, val_view=VAL)
    views.ensure_view(RETAIN, retain, None, val_view=VAL)
    views.ensure_view(FORGET, forget, {i: bad[i] for i in forget}, val_view=FORGET)
    return UnlearnData(retain_view=RETAIN, forget_view=FORGET, train_view=TRAIN, imgsz=IMGSZ)


def original_model() -> Path:
    """The original model of the case (FP32 file), trained once and then reused."""
    from nmu import train as nt
    from nmu.eval import run

    build_views()
    folder = nt.run_dir(BLOCK, ORIGINAL)
    fp32 = folder / "weights" / "last_fp32.pt"
    if (folder / "DONE").is_file() and fp32.is_file():
        return fp32
    model = run.as_module(smoke_path()).float()
    nt.train_module(
        ORIGINAL, model, paths.views_dir() / f"{TRAIN}.yaml", 0, EPOCHS, BLOCK,
        imgsz=IMGSZ, batch=16, nbs=16, workers=2, warmup_epochs=0, close_mosaic=0, plots=False,
    )  # fmt: skip
    return fp32
