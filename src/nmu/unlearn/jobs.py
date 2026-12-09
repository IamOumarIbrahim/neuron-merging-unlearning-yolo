"""One unlearning job, as ``scripts/unlearn.py`` runs it (spec Section 9.3, block A).

A job unlearns, saves the model, and evaluates it. Its folder is
``ckpt_dir()/A/<run_id>/``:

==============  ==============================================================
model.pt        the unlearned model, FP32, ``{"model": module, "train_args": {}}``
run_log.json    ``RunLog`` of the unlearning (wall time and GPU energy)
unlearn.json    what was run: model, flip set, method, setting, seed, time, energy
loss_log.json   one row per optimiser step (NegGrad+ and SCRUB)
metrics.json    ``unlearn.json`` plus the evaluation (``nmu.eval.evaluate``)
test_stats.npz  per-image test statistics (from the evaluation)
boxes.npz       per-box scores (from the evaluation)
DONE            written last
==============  ==============================================================

Jobs are idempotent. A finished job returns at once. A job that stopped after
saving the model only evaluates. A job whose folder holds other settings is an
error, never a silent reuse.
"""

from __future__ import annotations

import json
import re
from copy import deepcopy
from pathlib import Path

import torch

from nmu import paths

TRAIN_RUN = re.compile(r"T-([A-Za-z0-9]+)-([A-Za-z0-9_]+)-e([0-9]+)")
SAFE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")


def model_name_from_run_id(run_id: str) -> str | None:
    """``T-yolov8n-confusion_r10_s0-e100`` -> ``yolov8n`` (None for anything else)."""
    m = TRAIN_RUN.fullmatch(run_id)
    return m[1] if m else None


def resolve_model(arg: str | Path) -> tuple[Path, str | None]:
    """A model file, or a finished training run ID -> (checkpoint path, model name or None).

    A run ID such as ``T-yolov8n-confusion_r10_s0-e100`` means
    ``runs_dir()/T/<run id>/weights/last.pt``. Its run must be finished (``DONE``),
    because an unfinished run's ``last.pt`` is a model in the middle of training.
    """
    path = Path(arg)
    if path.is_file():
        return path, None
    text = str(arg)
    name = model_name_from_run_id(text)
    if name is None:
        if text.endswith(".pt") or "/" in text:
            raise FileNotFoundError(f"No model file {text}.")
        raise ValueError(
            f"{text!r} is not a file and not a training run ID such as "
            "T-yolov8n-confusion_r10_s0-e100."
        )
    folder = paths.runs_dir() / "T" / text
    if not folder.is_dir():
        raise FileNotFoundError(f"No training run {text} in the runs folder.")
    if not (folder / "DONE").is_file():
        raise RuntimeError(f"Training run {text} is not finished (no DONE file).")
    last = folder / "weights" / "last.pt"
    if not last.is_file():
        raise FileNotFoundError(f"Training run {text} has no weights/last.pt.")
    return last, name


# (depth, width) multiples of the YOLOv8 sizes, as in the old-style YAML of yolov8n.pt.
_V8_SIZES = {(0.33, 0.25): "n", (0.33, 0.5): "s", (0.67, 0.75): "m", (1.0, 1.0): "l",
             (1.0, 1.25): "x"}  # fmt: skip


def model_name_of(module: torch.nn.Module) -> str:
    """``yolov8n``, ``yolo11n``, ... from the model's YAML file name or, for checkpoints
    built from the old-style YOLOv8 YAML (no file name), from its blocks and multiples."""
    cfg = getattr(module, "yaml", None) or {}
    name = Path(str(cfg.get("yaml_file", ""))).stem
    if name:
        return name
    blocks = {type(m).__name__ for m in module.modules()}
    size = _V8_SIZES.get((cfg.get("depth_multiple"), cfg.get("width_multiple")))
    if "C2f" in blocks and "C3k2" not in blocks and size:
        return f"yolov8{size}"
    raise ValueError("Cannot tell the model name from the checkpoint: give --model-name.")


def describe(arg: str | Path | None) -> str | None:
    """How a model argument is recorded: a run ID as it is, a file by its name only."""
    if arg is None:
        return None
    return str(arg) if model_name_from_run_id(str(arg)) else Path(arg).name


def save_model(module: torch.nn.Module, path: Path) -> None:
    """Save an FP32 copy as ``{"model": module, "train_args": {}}``, written atomically.

    ``nmu.eval.run.as_module``, ``scripts/evaluate.py`` and ``YOLO(path)`` load it.
    """
    model = deepcopy(module).float().cpu().eval()
    for p in model.parameters():
        p.requires_grad_(False)
        p.grad = None
    for attr in ("criterion", "pt_path"):
        if hasattr(model, attr):
            setattr(model, attr, None)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save({"model": model, "train_args": {}}, tmp)
    tmp.replace(path)


def write_json(path: Path, obj) -> None:
    tmp = Path(path).with_name(Path(path).name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def choose_hparams(
    method: str,
    *,
    model_name: str,
    flip_id: str,
    config_dir: Path | None = None,
    grid_index: int | None = None,
    selected: bool = False,
    override: dict | None = None,
) -> tuple[dict, str]:
    """The settings of a run, and a label for them.

    ``grid_index``: setting ``c<k>`` of the grid. ``selected``: the setting chosen by
    the tuning protocol in ``configs/unlearn/<model>-<flip_type>.yaml``. The two
    exclude each other. ``override`` keys then replace values (for example the FT
    budget ablation: the selected ``lr0`` with ``epochs`` 1). ``override`` alone is a
    custom setting. Labels: ``c2``, ``selected:c1``, ``c2+override``,
    ``selected:c1+override``, ``custom``.
    """
    from nmu import flips
    from nmu.unlearn import grid_hparams, resolve_hparams, tune

    if grid_index is not None and selected:
        raise ValueError("--grid-index and --selected exclude each other.")
    if grid_index is None and not selected and not override:
        raise ValueError("Choose the settings: --grid-index, --selected or --hparams.")
    if grid_index is not None:
        base, label = grid_hparams(method, grid_index), f"c{int(grid_index)}"
    elif selected:
        flip_type = flips.parse_flip_id(flip_id)[0]
        section = tune.read_section(model_name, flip_type, method, config_dir)
        if section is None:
            path = tune.config_path(model_name, flip_type, config_dir)
            raise FileNotFoundError(
                f"No tuned setting for {method} in {path}. Run scripts/unlearn_tune.py first."
            )
        base, label = dict(section["hparams"]), f"selected:{section['selected']}"
    else:
        base, label = {}, "custom"
    if override:
        base.update(override)
        label = label + "+override" if label != "custom" else label
    return resolve_hparams(method, base), label


def eval_parts(ref) -> tuple[str, ...]:
    """Evaluation parts of a block A run: agreement only with a reference model."""
    parts = ("test", "forget", "control")
    return parts + ("agreement",) if ref is not None else parts


def _is_done(folder: Path, want_eval: bool) -> bool:
    if not all((folder / f).is_file() for f in ("DONE", "model.pt", "metrics.json")):
        return False
    if not want_eval:
        return True
    return bool(json.loads((folder / "metrics.json").read_text()).get("evaluated"))


def unlearn_job(
    *,
    model: str,
    flip_id: str,
    method: str,
    seed: int,
    run_id: str,
    grid_index: int | None = None,
    selected: bool = False,
    override: dict | None = None,
    ref: str | None = None,
    evaluate: bool = True,
    model_name: str | None = None,
    config_dir: Path | None = None,
    out_root: Path | None = None,
    data=None,
    batch: int = 16,
    workers: int | None = None,
    eval_batch: int = 32,
    limit: int | None = None,
) -> tuple[dict, bool]:
    """Run one job (see the module docstring). Returns (metrics, already done)."""
    import nmu.eval as ne
    from nmu.eval import run as er
    from nmu.unlearn import unlearn

    if not SAFE_NAME.fullmatch(run_id):
        raise ValueError(f"Bad run ID {run_id!r}: letters, digits, '_', '-' and '.' only.")
    folder = Path(out_root) if out_root is not None else paths.ckpt_dir() / "A"
    folder = folder / run_id
    if _is_done(folder, evaluate):
        return json.loads((folder / "metrics.json").read_text()), True

    path, name_from_id = resolve_model(model)
    module = er.as_module(path)
    name = model_name or name_from_id or model_name_of(module)
    hp, label = choose_hparams(
        method, model_name=name, flip_id=flip_id, config_dir=config_dir,
        grid_index=grid_index, selected=selected, override=override,
    )  # fmt: skip
    ref_path = resolve_model(ref)[0] if ref is not None else None
    want = {"model": name, "source": describe(model), "flip_id": flip_id, "method": method,
            "hparams": hp, "seed": int(seed)}  # fmt: skip

    record_path = folder / "unlearn.json"
    if (folder / "model.pt").is_file() and record_path.is_file():
        record = json.loads(record_path.read_text())
        old = {k: record.get(k) for k in want}
        if old != json.loads(json.dumps(want)):
            raise ValueError(
                f"{folder.name} already holds another run ({old}). Use another run ID."
            )
    else:
        folder.mkdir(parents=True, exist_ok=True)
        for stale in ("DONE", "metrics.json", "unlearn.json", "loss_log.json"):
            (folder / stale).unlink(missing_ok=True)
        edited, info = unlearn(
            module, method, flip_id, hp, seed, data=data, out_dir=folder, run_id=run_id,
            batch=batch, workers=workers,
        )  # fmt: skip
        loss_log = info.pop("loss_log", None)
        save_model(edited, folder / "model.pt")
        if loss_log is not None:
            write_json(folder / "loss_log.json", loss_log)
        extra = {k: v for k, v in info.items() if k not in want}  # time, energy, steps, ...
        record = {"run_id": run_id, **want, "setting": label, **extra}
        write_json(record_path, record)

    metrics = {**record, "evaluated": False}
    if evaluate:
        (folder / "DONE").unlink(missing_ok=True)
        result = ne.evaluate(
            folder / "model.pt", flip_id, ref_path, eval_parts(ref), out_dir=folder,
            batch=eval_batch, limit=limit,
        )  # fmt: skip
        metrics.update(result, evaluated=True, ref=describe(ref), eval_limit=limit)
    ne.save_metrics(metrics, folder / "metrics.json")
    (folder / "DONE").write_text("ok\n")
    return metrics, False
