"""The tuning protocol of spec Section 9.3.

Tune once per model and flip type, on seed 0 at the 10% rate. For each of the four
grid settings, two numbers a practitioner has: the validation mAP50-95
(Ultralytics on the ``val`` view) and the mean bad-class score on the forget boxes
(``bad_score_mean``). Rule: among the settings whose validation mAP50-95 is at most
1.0 point below the original model's, choose the lowest mean bad score (a tie goes
to the lower index). If none qualifies, choose the best validation mAP50-95.

The choice and all four rows go to ``configs/unlearn/<model>-<flip_type>.yaml``
(tracked, small, no paths), one section per method. Each setting's model and
numbers are kept under ``ckpt_dir()/A/tune-<model>-<flip_id>-<method>-c<k>/``, so a
stopped tuning job resumes where it stopped.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import yaml

from nmu import paths

TOL = 0.01  # 1.0 mAP point (mAP is stored as a fraction)
_EPS = 1e-9  # "exactly 1.0 point below" must qualify despite rounding
HEADER = (
    "# Unlearning settings chosen by scripts/unlearn_tune.py (spec Section 9.3 tuning\n"
    "# protocol). One section per method. Written by the script: do not edit by hand.\n"
)


def config_path(model_name: str, flip_type: str, config_dir: Path | None = None) -> Path:
    folder = Path(config_dir) if config_dir is not None else paths.repo_root() / "configs" / "unlearn"
    return folder / f"{model_name}-{flip_type}.yaml"


def load_config(path: Path) -> dict:
    path = Path(path)
    return (yaml.safe_load(path.read_text()) or {}) if path.is_file() else {}


def read_section(
    model_name: str, flip_type: str, method: str, config_dir: Path | None = None
) -> dict | None:
    """The tuned section of one method, or None."""
    cfg = load_config(config_path(model_name, flip_type, config_dir))
    return (cfg.get("methods") or {}).get(method)


def write_section(path: Path, model_name: str, flip_type: str, method: str, section: dict) -> None:
    """Write one method's section, keeping the other methods. Atomic."""
    path = Path(path)
    cfg = load_config(path)
    if cfg and (cfg.get("model"), cfg.get("flip_type")) != (model_name, flip_type):
        raise ValueError(f"{path} belongs to {cfg.get('model')}-{cfg.get('flip_type')}.")
    methods = dict(cfg.get("methods") or {})
    methods[method] = section
    out = {"model": model_name, "flip_type": flip_type, "methods": dict(sorted(methods.items()))}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(HEADER + yaml.safe_dump(out, sort_keys=False))
    tmp.replace(path)


def _qualifies(val_map: float, original_val_map: float, tol: float) -> bool:
    return not math.isnan(val_map) and original_val_map - val_map <= tol + _EPS


def select(rows: list[dict], original_val_map: float, tol: float = TOL) -> tuple[int, str]:
    """Index of the chosen setting and the rule that chose it.

    ``rows`` hold ``val_map`` and ``bad_score``. Both are fractions (0 to 1).
    """
    if not rows:
        raise ValueError("No settings to choose from.")
    ok = [i for i, r in enumerate(rows) if _qualifies(r["val_map"], original_val_map, tol)]
    if ok:
        best = min(ok, key=lambda i: (rows[i]["bad_score"], i))
        return best, "lowest bad score among settings within 1.0 point of the original"
    scored = [i for i, r in enumerate(rows) if not math.isnan(r["val_map"])] or [0]
    best = max(scored, key=lambda i: (rows[i]["val_map"], -i))
    return best, "none within 1.0 point of the original: best validation mAP50-95"


def _round(x, digits: int):
    return None if x is None else round(float(x), digits)


def _original_val_map(model, model_name, flip_id, val_view, work_root: Path, batch: int) -> float:
    """The original model's validation mAP50-95, computed once per model and flip set."""
    from nmu.eval import run as er

    path = work_root / f"tune-{model_name}-{flip_id}-original.json"
    if path.is_file():
        saved = json.loads(path.read_text())
        if saved.get("val_view") == val_view:
            return float(saved["val_map"])
    value = float(er.ultra_val(model, val_view, batch=batch)["map"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"val_view": val_view, "val_map": value}, indent=2) + "\n")
    return value


def _setting(model, method, flip_id, k, hp, folder: Path, *, seed, data, val_view, batch,
             workers, eval_batch) -> dict:  # fmt: skip
    """Unlearn with one setting, save the model, measure the two numbers. Resumable."""
    from nmu.eval import run as er
    from nmu.unlearn import bad_score_mean, jobs, resolve_hparams, unlearn

    want = resolve_hparams(method, hp)
    done = folder / "DONE"
    if done.is_file():
        row = json.loads((folder / "tune.json").read_text())
        if row["hparams"] == json.loads(json.dumps(want)) and row.get("val_view") == val_view:
            return row
    done.unlink(missing_ok=True)
    folder.mkdir(parents=True, exist_ok=True)
    edited, info = unlearn(model, method, flip_id, want, seed, data=data, out_dir=folder,
                           run_id=folder.name, batch=batch, workers=workers)  # fmt: skip
    jobs.save_model(edited, folder / "model.pt")
    row = {
        "setting": f"c{k}",
        "hparams": info["hparams"],
        "val_map": _round(er.ultra_val(edited, val_view, batch=eval_batch)["map"], 6),
        "bad_score": _round(
            bad_score_mean(edited, view=data.forget_view, imgsz=data.imgsz, batch=eval_batch), 6
        ),
        "wall_s": _round(info["wall_s"], 1),
        "energy_kwh": _round(info["energy_kwh"], 7),
        "steps": int(info["steps"]),
        "val_view": val_view,
    }
    if "n_dampened" in info:
        row["n_dampened"] = int(info["n_dampened"])
    jobs.write_json(folder / "tune.json", row)
    done.write_text("ok\n")
    return row


def tune(
    model,
    method: str,
    flip_id: str,
    *,
    model_name: str,
    seed: int = 0,
    config_dir: Path | None = None,
    work_root: Path | None = None,
    data=None,
    val_view: str = "val",
    overrides: dict | None = None,
    batch: int = 16,
    workers: int | None = None,
    eval_batch: int = 32,
) -> dict:
    """Run the four grid settings of ``method`` and write the choice. Returns its section.

    ``overrides`` replace grid values in every setting (tests use ``{"epochs": 1}``);
    keys the method does not have are ignored. A section already tuned on the same
    flip set, seed and overrides is returned as it is.
    """
    from nmu import flips
    from nmu.eval import run as er
    from nmu.unlearn import GRIDS, METHODS, loaders

    flip_type = flips.parse_flip_id(flip_id)[0]
    path = config_path(model_name, flip_type, config_dir)
    mod = METHODS.get(method)
    if mod is None:
        raise ValueError(f"Unknown method {method!r}.")
    keys = set(mod.REQUIRED) | set(mod.DEFAULTS)
    overrides = {k: v for k, v in (overrides or {}).items() if k in keys}
    old = read_section(model_name, flip_type, method, config_dir)
    if (
        old is not None
        and old.get("tuned_on") == flip_id
        and old.get("seed") == seed
        and old.get("val_view") == val_view
        and old.get("overrides") == overrides
        and len(old.get("rows", [])) == len(GRIDS[method])
    ):
        return old

    data = loaders.resolve_data(flip_id, data)
    work_root = Path(work_root) if work_root is not None else paths.ckpt_dir() / "A"
    net = er.as_module(model)
    original = _round(_original_val_map(net, model_name, flip_id, val_view, work_root, eval_batch), 6)
    rows = []
    for k, base in enumerate(GRIDS[method]):
        folder = work_root / f"tune-{model_name}-{flip_id}-{method}-c{k}"
        rows.append(_setting(net, method, flip_id, k, {**base, **overrides}, folder, seed=seed,
                             data=data, val_view=val_view, batch=batch, workers=workers,
                             eval_batch=eval_batch))  # fmt: skip
    index, rule = select(rows, original)
    for r in rows:
        r["qualifies"] = _qualifies(r["val_map"], original, TOL)
        r.pop("val_view", None)
    section = {
        "tuned_on": flip_id,
        "seed": seed,
        "val_view": val_view,
        "overrides": overrides,
        "original_val_map": original,
        "rule": rule,
        "selected": f"c{index}",
        "hparams": dict(rows[index]["hparams"]),  # a copy: no YAML alias
        "rows": rows,
    }
    write_section(path, model_name, flip_type, method, section)
    return read_section(model_name, flip_type, method, config_dir)
