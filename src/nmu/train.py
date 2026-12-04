"""Training wrapper: shared recipe, resume, run log, in-memory model training.

A run folder is ``runs_dir()/<block>/<run_id>/``. It is finished when it holds a
``DONE`` file. ``train`` skips a finished run, resumes an unfinished run from
``weights/last.pt`` and otherwise starts from the pretrained weights. Every
experiment uses ``last.pt``, never ``best.pt``.
"""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import yaml

from nmu import paths
from nmu.runlog import RunLog

# Settings that are the wrapper's own: never passed on to Ultralytics.
_OWN_KEYS = {"run_id", "block", "model_name"}


def load_recipe(path: Path | None = None) -> dict:
    """The shared training recipe (``configs/recipe.yaml`` unless ``path`` is given)."""
    path = Path(path) if path else paths.repo_root() / "configs" / "recipe.yaml"
    return yaml.safe_load(path.read_text())


def run_dir(block: str, run_id: str) -> Path:
    return paths.runs_dir() / block / run_id


def parse_overrides(argv: list[str]) -> dict:
    """``["--cache", "false", "--imgsz", "320"]`` -> ``{"cache": False, "imgsz": 320}``."""
    if len(argv) % 2 or any(not a.startswith("--") for a in argv[::2]):
        raise ValueError(f"Expected pairs '--key value', got {argv}.")
    return {k[2:].replace("-", "_"): yaml.safe_load(v) for k, v in zip(argv[::2], argv[1::2])}


def _merged_config(run_id, model, data, seed, epochs, block, overrides) -> dict:
    """Recipe, then the call's arguments, then the overrides (the last one wins)."""
    cfg = load_recipe()
    cfg.update(
        run_id=run_id, model_name=model, block=block, data=str(data), seed=seed, epochs=epochs
    )
    cfg.update(overrides)
    return cfg


def _ultralytics_args(cfg: dict, run_folder: Path) -> dict:
    args = {k: v for k, v in cfg.items() if k not in _OWN_KEYS}
    args.update(project=str(run_folder.parent), name=run_folder.name, exist_ok=True)
    return args


def _trim_results(csv_path: Path, keep_rows: int) -> None:
    """Keep the header and the first ``keep_rows`` rows of ``results.csv``.

    A kill between the CSV write and the checkpoint save leaves one row too many.
    The epoch is trained again, so its old row has to go.
    """
    if not csv_path.is_file():
        return
    lines = csv_path.read_text().splitlines()
    if len(lines) - 1 > keep_rows:
        csv_path.write_text("\n".join(lines[: keep_rows + 1]) + "\n")


def _last_row_metrics(csv_path: Path) -> dict[str, float]:
    """The last row of ``results.csv`` as ``{column: number}``."""
    with open(csv_path, newline="") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        last = [row for row in reader if row][-1]
    return {h: float(v) for h, v in zip(header, last)}


def _checkpoint_state(last: Path, epochs: int) -> str:
    """``"none"``, ``"resume"`` or ``"finished"`` for the run's ``last.pt``."""
    import torch

    if not last.is_file():
        return "none"
    try:
        ckpt = torch.load(last, map_location="cpu", weights_only=False)
    except Exception as exc:  # noqa: BLE001 - any broken file means "start again"
        print(f"[nmu.train] {last} cannot be read ({exc!r}); training starts again.")
        last.rename(last.with_suffix(".pt.corrupt"))
        return "none"
    saved_epochs = (ckpt.get("train_args") or {}).get("epochs", epochs)
    if saved_epochs != epochs:
        raise ValueError(
            f"{last.parent.parent} was trained with epochs={saved_epochs}, "
            f"but epochs={epochs} was asked. Use another run_id."
        )
    epoch = ckpt.get("epoch", -1)
    if epoch == -1 or epoch + 1 >= epochs:  # stripped after the last epoch, or the last epoch saved
        return "finished"
    _trim_results(last.parent.parent / "results.csv", keep_rows=epoch + 1)
    return "resume"


def _finish(folder: Path) -> None:
    """``metrics.json`` from the last row of ``results.csv``, then ``DONE``."""
    metrics = _last_row_metrics(folder / "results.csv")
    (folder / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    (folder / "DONE").write_text("ok\n")


def train(
    run_id: str,
    model: str,
    data: Path,
    seed: int,
    epochs: int,
    block: str = "T",
    **overrides,
) -> Path:
    """Train ``model`` ("yolov8n", "yolo11n", ...) on the dataset YAML ``data``.

    Returns the run folder. Finished runs are skipped, unfinished runs resume.
    """
    folder = run_dir(block, run_id)
    if (folder / "DONE").is_file():
        return folder
    paths.setup_ultralytics()
    from ultralytics import YOLO

    cfg = _merged_config(run_id, model, data, seed, epochs, block, overrides)
    folder.mkdir(parents=True, exist_ok=True)
    with RunLog(folder, cfg):
        state = _checkpoint_state(folder / "weights" / "last.pt", epochs)
        if state == "resume":
            YOLO(folder / "weights" / "last.pt").train(resume=True)
        elif state == "none":
            YOLO(paths.pretrained(f"{model}.pt")).train(**_ultralytics_args(cfg, folder))
        _finish(folder)
    return folder


def smoke_views() -> tuple[Path, Path]:
    """Build (or keep) the tiny views ``smoke64`` (64 training images) and ``smoke32``.

    Returns the dataset YAMLs of ``smoke64`` and ``smoke32``. ``smoke64`` validates
    on ``smoke32``, which is built first.
    """
    from nmu import views
    from nmu.data import voc

    smoke32, _ = views.ensure_view("smoke32", voc.split_ids("val")[:32], val_view="smoke32")
    smoke64, _ = views.ensure_view("smoke64", voc.split_ids("train")[:64], val_view="smoke32")
    return smoke64, smoke32


def remove_run(block: str, run_id: str) -> None:
    """Delete one run folder. Only for smoke and test runs."""
    shutil.rmtree(run_dir(block, run_id), ignore_errors=True)
