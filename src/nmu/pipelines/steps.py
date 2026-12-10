"""Run-time steps of blocks B, C, D and L. Each script in ``scripts/pipeline_*.py`` is a
thin wrapper around one function here.

==================  ==============================================================
``compress_point``  one compressed model (``K-...``): compress or recover, save, evaluate
``sweep``           the points of one ``pipeline_compress.py`` job
``order_pipeline``  one block C pipeline: R→M, U→M, M→U or O→M
``ratio_rule``      mild and strong of one model, written to ``ratios.yaml``
``projection``      the H3.3 projection report of one unit (CSV)
``latency``         parameters, FLOPs, size and latency of one architecture
==================  ==============================================================

Every step names models by ID and finds their files with ``nmu.paths``. Every step is
idempotent: an output counts as finished only when its ``DONE`` file exists, and
``DONE`` is written last, after files that were written to a temporary name and then
renamed. A folder without ``DONE`` (a job killed halfway) is cleaned and made again.

Folders:

* ``ckpt_dir()/K/<K id>/``: ``model.pt`` (only when another step reads it: mild and
  strong, every block C model, every recovery result), ``report.json`` (the
  compression report), ``DONE``. Evaluations in ``eval-<flip id>/`` (``metrics.json``,
  ``test_stats.npz``, ``boxes.npz``, ``DONE``).
* ``ckpt_dir()/U/<U id>/``: ``M→U`` models (the ``nmu.unlearn.jobs`` format) and their
  ``eval-<flip id>/``.
* ``ckpt_dir()/B/ratio-rule/<model>/``, ``ckpt_dir()/D/projection/<unit>.csv``,
  ``ckpt_dir()/L/<architecture id>/``.

Agreement keys: ``agree_f1_raw`` is always the agreement with the plain retraining
model. ``agree_f1`` is the agreement with the compressed retraining model of the same
setting (blocks C and D, at mild and strong). For the compressed retraining model itself
it is 1.0 without a pass.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path

from nmu.pipelines import ids
from nmu.pipelines import ratios as rat

FULL = ("test", "forget", "control", "agreement")
NM_T = 0.1  # nm_* cosine threshold of the core study (spec 9.4)
STALE = ("DONE", "model.pt", "model.pt.tmp", "report.json", "report.json.tmp")
EVAL_STALE = ("DONE", "metrics.json", "metrics.json.tmp", "test_stats.npz", "boxes.npz")


@dataclass
class Hooks:
    """Test settings. The defaults are the study's."""

    limit: int | None = None       # first N images of every evaluation and recovery view
    batch: int = 32                # evaluation batch
    calib_n: int = 512             # calibration images
    recover_epochs: int = 5
    recover_batch: int = 16
    workers: int | None = None
    unlearn_batch: int = 16
    config_dir: Path | None = None  # tuned unlearning settings (configs/unlearn/)
    data: dict | None = None        # UnlearnData fields for the unlearning (test views)
    hparams: dict | None = None     # override of the tuned unlearning setting
    extra: dict = field(default_factory=dict)  # recovery overrides (imgsz, ...)
    lat_runs: int | None = None     # latency runs (default 300, warm-up 50)
    allow_busy: bool = False        # keep a latency measured on a busy GPU


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------


def k_root() -> Path:
    from nmu import paths

    return paths.ckpt_dir() / "K"


def u_root() -> Path:
    from nmu import paths

    return paths.ckpt_dir() / "U"


def write_json(path: Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def _clean(folder: Path, names) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        (folder / name).unlink(missing_ok=True)


def resolve(model_id: str) -> Path:
    """A finished model ID -> its model file. Error if it is missing or not finished."""
    from nmu import paths

    kind = model_id.split("-", 1)[0]
    if kind == "T":
        folder, name = paths.runs_dir() / "T" / model_id, "weights/last.pt"
    elif kind == "A":
        folder, name = paths.ckpt_dir() / "A" / model_id, "model.pt"
    elif kind == "K":
        folder, name = k_root() / model_id, "model.pt"
    elif kind == "U":
        folder, name = u_root() / model_id, "model.pt"
    else:
        raise ValueError(f"{model_id!r} is not a model ID (T-, A-, K- or U-).")
    if not (folder / "DONE").is_file():
        raise RuntimeError(f"Model {model_id} is not finished (no DONE). Its job must run first.")
    if not (folder / name).is_file():
        raise FileNotFoundError(f"Model {model_id} has no {name}.")
    return folder / name


# ---------------------------------------------------------------------------
# One compressed model
# ---------------------------------------------------------------------------


@dataclass
class Point:
    source: str
    method: str
    repair: str
    p: float | None
    design: dict | None = None
    region: str = "all"
    rec: str | None = None

    @property
    def id(self) -> str:
        return ids.k_id(self.source, self.method, self.repair, self.p, design=self.design,
                        region=self.region, rec=self.rec)  # fmt: skip

    @property
    def base(self) -> Point:
        return replace(self, rec=None)

    @property
    def plain(self) -> bool:
        return self.design is None and self.region == "all"


def _view(view: str, hooks: Hooks) -> str:
    """The view itself, or its first ``hooks.limit`` images (tests)."""
    if hooks.limit is None:
        return view
    import nmu.eval as ne

    return ne._view(view, hooks.limit)


def _compress(pt: Point, flip: str, hooks: Hooks):
    """Compress the source model (no recovery). Returns (module, report)."""
    import nmu.compress as nc

    seed = ids.parse_flip(flip)[2]
    calib = None
    if pt.repair == "calib":
        from nmu.compress.repair import calib_ids

        calib = calib_ids(ids.retain_view(flip), n=hooks.calib_n, seed=seed)
    t = NM_T if pt.method.startswith("nm_") else None
    net, report = nc.compress(
        resolve(pt.source), pt.method, pt.p or 0.0, pt.repair, calib_ids=calib,
        region=pt.region, group_design=pt.design, seed=seed, t=t,
    )  # fmt: skip
    report.update(id=pt.id, source=pt.source, flip_id=flip, calib_view=(
        ids.retain_view(flip) if calib else None), calib_n=len(calib) if calib else 0)  # fmt: skip
    return net, report


def _recover(pt: Point, flip: str, base_net, base_report: dict, hooks: Hooks):
    """The recovery fine-tune of a compressed model (spec 9.7). Returns (module, report)."""
    from nmu.compress import recover as rc

    seed = ids.parse_flip(flip)[2]
    over = {"batch": hooks.recover_batch, **hooks.extra}
    if hooks.workers is not None:
        over["workers"] = hooks.workers
    t0 = time.perf_counter()
    net = rc.recover(base_net, _view(pt.rec, hooks), run_id=pt.id, seed=seed,
                     epochs=hooks.recover_epochs, block="K", **over)  # fmt: skip
    report = {**base_report, "id": pt.id, "base": pt.base.id,
              "recover": {"view": pt.rec, "epochs": hooks.recover_epochs, "seed": seed,
                          "wall_s": time.perf_counter() - t0}}  # fmt: skip
    return net, report


def point_done(pt: Point) -> bool:
    return (k_root() / pt.id / "DONE").is_file()


def ensure_point(pt: Point, flip: str, keep: bool, hooks: Hooks) -> Callable:
    """Make the compressed model ``pt`` unless it is finished. Returns a function that
    gives the model (from ``model.pt``, or the module made now, or made again in memory).

    ``keep``: save ``model.pt`` (another step reads it). A recovered model is always
    kept, and so is the model it starts from.
    """
    from nmu.compress import io

    keep = keep or pt.rec is not None
    folder = k_root() / pt.id
    model_file = folder / "model.pt"
    if point_done(pt) and (model_file.is_file() or not keep):
        if model_file.is_file():
            return lambda: io.load_model(model_file)
        return lambda: _make(pt, flip, hooks)[0]
    if not point_done(pt):
        _clean(folder, STALE)
    net, report = _make(pt, flip, hooks)
    if keep:
        io.save_model(net, model_file, report)
    write_json(folder / "report.json", report)
    (folder / "DONE").write_text("ok\n")
    return lambda: net


def _make(pt: Point, flip: str, hooks: Hooks):
    if pt.rec is None:
        return _compress(pt, flip, hooks)
    base = ensure_point(pt.base, flip, True, hooks)
    report = json.loads((k_root() / pt.base.id / "report.json").read_text())
    return _recover(pt, flip, base(), report, hooks)


def _eval_done(folder: Path, record: dict) -> dict | None:
    if not ((folder / "DONE").is_file() and (folder / "metrics.json").is_file()):
        return None
    old = json.loads((folder / "metrics.json").read_text())
    if {k: old.get(k) for k in record} != json.loads(json.dumps(record)):
        raise ValueError(
            f"{folder} already holds an evaluation with other settings "
            f"({ {k: old.get(k) for k in record} }). Delete the folder to evaluate again."
        )
    return old


def evaluate_model(
    folder: Path,
    model_id: str,
    get_model: Callable,
    flip: str | None,
    parts,
    refs: dict | None,
    hooks: Hooks,
) -> dict:
    """Evaluate one model into ``folder`` (``DONE`` last). Returns the metrics.

    ``refs``: ``{"agree_f1_raw": plain retraining ID, "agree_f1": compressed retraining
    ID}``. The agreement part needs ``agree_f1_raw``.
    """
    import nmu.eval as ne

    parts = list(ne.parse_parts(parts))
    refs = dict(refs or {})
    if "agreement" in parts and "agree_f1_raw" not in refs:
        raise ValueError("The agreement part needs the plain retraining reference.")
    record = {"model": model_id, "flip_id": flip, "parts": parts, "refs": refs,
              "eval_limit": hooks.limit}  # fmt: skip
    old = _eval_done(folder, record)
    if old is not None:
        return old
    _clean(folder, EVAL_STALE)
    raw = resolve(refs["agree_f1_raw"]) if "agreement" in parts else None
    cref = refs.get("agree_f1") if "agreement" in parts else None
    cref_path = resolve(cref) if cref and cref != model_id else None
    net = get_model()
    metrics = ne.evaluate(net, flip, raw, parts, out_dir=folder, batch=hooks.batch,
                          limit=hooks.limit)  # fmt: skip
    if "agree_f1" in metrics:
        metrics["agree_f1_raw"] = metrics.pop("agree_f1")
    if cref == model_id:
        metrics["agree_f1"] = 1.0
    elif cref_path is not None:
        extra = ne.evaluate(net, None, cref_path, ["agreement"], batch=hooks.batch,
                            limit=hooks.limit)  # fmt: skip
        metrics["agree_f1"] = extra["agree_f1"]
        metrics["eval_seconds"] += extra["eval_seconds"]
    ne.save_metrics({**record, **metrics}, folder / "metrics.json")
    (folder / "DONE").write_text("ok\n")
    return {**record, **metrics}


def compress_point(
    source_id: str,
    method: str,
    repair: str,
    p: float | None,
    *,
    flip_id: str,
    design: dict | None = None,
    region: str = "all",
    recover_view: str | None = None,
    parts=(),
    refs: dict | None = None,
    keep: bool = False,
    eval_name: str | None = None,
    hooks: Hooks | None = None,
) -> dict:
    """One compressed model: compress ``source_id`` (seed and calibration from
    ``flip_id``), optionally recover on ``recover_view``, save, evaluate ``parts`` in
    ``eval-<flip_id>/`` (or ``eval_name``). Returns ``{"id": ..., "metrics": ...}``.
    """
    hooks = hooks or Hooks()
    p = None if method in ids.QUANT else p
    pt = Point(source_id, method, repair, p, design, region, recover_view)
    get_model = ensure_point(pt, flip_id, keep, hooks)
    out = {"id": pt.id, "metrics": None}
    if parts:
        folder = k_root() / pt.id / (eval_name or f"eval-{flip_id}")
        out["metrics"] = evaluate_model(folder, pt.id, get_model, flip_id, parts, refs, hooks)
    return out


def _setting(text: str | None) -> tuple[dict | None, str]:
    if text is None:
        return None, "all"
    if text.startswith("G"):
        return ids.parse_design(text), "all"
    if text not in ids.REGIONS:
        raise ValueError(f"{text!r} is not a design (G1:5) or a region.")
    return None, text


def sweep(
    source: str,
    flip_id: str,
    method: str,
    repair: str,
    *,
    points: list[str] | None,
    settings: list[str] | None = None,
    full_at: str = "all",
    other_parts: list[str] | None = None,
    ref: str | None = None,
    cref: str | None = None,
    keep: str = "none",
    recover_view: str | None = None,
    hooks: Hooks | None = None,
) -> list[dict]:
    """The points of one ``pipeline_compress.py`` job (see ``nmu.pipelines.bcdl``).

    Each point is finished on its own, so a rerun skips finished points. Mild and strong
    are read from ``ratios.yaml`` when the job needs them.
    """
    hooks = hooks or Hooks()
    if full_at not in ("all", "ms", "none"):
        raise ValueError(f"full_at must be all, ms or none, not {full_at!r}.")
    model = ids.model_of(source)
    pts = [None] if method in ids.QUANT else list(points or [])
    sets = list(settings) if settings else [None]
    needs = full_at == "ms" or keep == "ms" or cref is not None
    needs = needs or any(x in ids.SYMBOLIC for x in pts if x is not None)
    ms = set(rat.mild_strong(model)) if needs else set()
    out = []
    for ptext in pts:
        p = None if ptext is None else rat.value(model, ptext)
        for stext in sets:
            design, region = _setting(stext)
            is_ms = p is not None and stext is None and any(abs(p - x) < 1e-9 for x in ms)
            full = full_at == "all" or (full_at == "ms" and is_ms)
            parts = list(FULL) if full else list(other_parts or [])
            refs = None
            if full:
                if ref is None:
                    raise ValueError("Full evaluation needs --ref (the retraining model).")
                refs = {"agree_f1_raw": ref}
                if cref is not None and is_ms:
                    refs["agree_f1"] = ids.k_id(cref, method, repair, p, design=design,
                                                region=region, rec=recover_view)  # fmt: skip
            out.append(compress_point(
                source, method, repair, p, flip_id=flip_id, design=design, region=region,
                recover_view=recover_view, parts=parts, refs=refs,
                keep=(keep == "ms" and is_ms), hooks=hooks,
            ))  # fmt: skip
    return out


# ---------------------------------------------------------------------------
# Block C
# ---------------------------------------------------------------------------


def _unlearn_data(hooks: Hooks):
    if hooks.data is None:
        return None
    from nmu.unlearn.loaders import UnlearnData

    return UnlearnData(**hooks.data)


def order_pipeline(
    unit: str,
    pipeline: str,
    method: str,
    ratio: str | float,
    recover: bool,
    *,
    repair: str = "ar",
    unlearn: str | None = None,
    hooks: Hooks | None = None,
) -> dict:
    """One block C pipeline (spec 9.7). Returns ``{"id": final model ID, "metrics": ...}``.

    ``R→M``, ``O→M`` and ``U→M`` compress the retraining, original or block A unlearned
    model (and recover on the retain view). ``M→U`` takes the compressed original of
    ``O→M`` and unlearns it with the tuned setting of ``unlearn`` (same seed). Every
    model is saved. Evaluation: full parts, references the plain retraining model and
    the ``R→M`` model of the same setting.
    """
    hooks = hooks or Hooks()
    if pipeline not in ids.PIPELINES:
        raise ValueError(f"pipeline must be one of {ids.PIPELINES}, not {pipeline!r}.")
    if (pipeline in ("UM", "MU")) != (unlearn is not None):
        raise ValueError("U→M and M→U need --unlearn, R→M and O→M take none.")
    model, flip = ids.parse_unit(unit)
    seed = ids.parse_flip(flip)[2]
    retain = ids.retain_view(flip)
    orig, retrain = ids.train_id(model, flip), ids.train_id(model, retain)
    p = rat.value(model, ratio)
    rec = retain if recover else None
    refs = {"agree_f1_raw": retrain,
            "agree_f1": ids.k_id(retrain, method, repair, p, rec=rec)}  # fmt: skip
    if pipeline != "MU":
        source = {"RM": retrain, "OM": orig}.get(pipeline) or ids.unlearned_id(model, flip, unlearn)
        return compress_point(source, method, repair, p, flip_id=flip, recover_view=rec,
                              parts=FULL, refs=refs, keep=True, hooks=hooks)  # fmt: skip

    from nmu.compress import io
    from nmu.unlearn.jobs import unlearn_job

    pt = Point(orig, method, repair, p, rec=rec)
    ensure_point(pt, flip, True, hooks)
    uid = ids.mu_id(unlearn, pt.id)
    unlearn_job(
        model=str(resolve(pt.id)), flip_id=flip, method=unlearn, seed=seed, run_id=uid,
        selected=True, override=hooks.hparams, evaluate=False, model_name=model,
        config_dir=hooks.config_dir, out_root=u_root(), data=_unlearn_data(hooks),
        batch=hooks.unlearn_batch, workers=hooks.workers, eval_batch=hooks.batch,
        limit=hooks.limit,
    )  # fmt: skip
    folder = u_root() / uid
    write_json(folder / "pipeline.json", {"id": uid, "compressed": pt.id, "unlearn": unlearn,
                                          "unit": unit, "seed": seed})  # fmt: skip
    metrics = evaluate_model(folder / f"eval-{flip}", uid, lambda: io.load_model(resolve(uid)),
                             flip, FULL, refs, hooks)  # fmt: skip
    return {"id": uid, "metrics": metrics}


# ---------------------------------------------------------------------------
# Ratio rule
# ---------------------------------------------------------------------------


def ratio_rule(
    model: str,
    *,
    flip: str = "confusion_r10_s0",
    variant: str = "fold-ar",
    points: list[float] = (0.1, 0.2, 0.3, 0.5, 0.7),
    mild_drop: float = 1.0,
    strong_drop: float = 5.0,
    epochs: int = 100,
    hooks: Hooks | None = None,
) -> dict:
    """Decide mild and strong for ``model`` and write its entry in ``ratios.yaml``.

    For each p: the retraining model is compressed with ``variant``, recovered on its
    retain view and scored on validation (``eval-val/``). These are the block C ``R→M``
    models of this seed (same IDs). An entry with the same rule is kept as it is.
    """
    hooks = hooks or Hooks()
    from nmu import paths

    method, repair = ids.parse_variant(variant)
    retain = ids.retain_view(flip)
    retrain = ids.train_id(model, retain, epochs)
    rule = {"flip": flip, "variant": variant, "points": [float(p) for p in points],
            "mild_drop": float(mild_drop), "strong_drop": float(strong_drop),
            "eval_limit": hooks.limit}  # fmt: skip
    old = rat.read_all().get(model)
    if old and "mild" in old:
        if old.get("rule") != rule:
            raise ValueError(f"{rat.path().name} holds {model} with another rule "
                             f"({old.get('rule')}). Remove the entry to decide again.")  # fmt: skip
        return old

    folder = paths.ckpt_dir() / "B" / "ratio-rule" / model
    base = evaluate_model(folder / "retrain-val", retrain, lambda: resolve(retrain), None,
                          ["val"], None, hooks)  # fmt: skip
    maps, models = {}, {}
    for p in points:
        out = compress_point(retrain, method, repair, float(p), flip_id=flip, recover_view=retain,
                             parts=["val"], keep=True, eval_name="eval-val", hooks=hooks)  # fmt: skip
        maps[float(p)] = float(out["metrics"]["val_map"])
        models[float(p)] = out["id"]
    mild, strong, drops = rat.decide(base["val_map"], maps, mild_drop, strong_drop)
    data = {
        "mild": mild, "strong": strong, "rule": rule, "retrain": retrain,
        "retrain_val_map": float(base["val_map"]),
        "val_map": {p: maps[p] for p in maps},
        "drop_points": {p: round(drops[p], 4) for p in drops},
        "models": {p: models[p] for p in models},
    }  # fmt: skip
    rat.write_entry(model, data)
    return data


# ---------------------------------------------------------------------------
# Projection report (block D, H3.3)
# ---------------------------------------------------------------------------


def projection_path(unit: str) -> Path:
    from nmu import paths

    return paths.ckpt_dir() / "D" / "projection" / f"{unit}.csv"


def projection(
    unit: str,
    *,
    points: list[float] = (0.1, 0.2, 0.3, 0.5, 0.7),
    repair: str = "ar",
    methods: list[str] = ("ft", "neggrad_plus", "scrub", "ssd"),
    epochs: int = 100,
) -> Path:
    """``projection_report(original, unlearned, p, seed, repair)`` for every unlearned
    model of the unit and every p, in one CSV (the M06b columns plus ``unit``,
    ``method``, ``p``). ``<unit>.DONE`` is written last."""
    import pandas as pd

    from nmu.compress.analysis import projection_report

    out = projection_path(unit)
    done = out.with_name(f"{unit}.DONE")
    if done.is_file() and out.is_file():
        return out
    done.unlink(missing_ok=True)
    model, flip = ids.parse_unit(unit)
    seed = ids.parse_flip(flip)[2]
    orig = resolve(ids.train_id(model, flip, epochs))
    frames = []
    for u in methods:
        unl = resolve(ids.unlearned_id(model, flip, u))
        for p in points:
            df = projection_report(orig, unl, float(p), seed=seed, repair=repair)
            df.insert(0, "p", float(p))
            df.insert(0, "method", u)
            df.insert(0, "unit", unit)
            frames.append(df)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    pd.concat(frames, ignore_index=True).to_csv(tmp, index=False)
    tmp.replace(out)
    done.write_text("ok\n")
    return out


# ---------------------------------------------------------------------------
# Efficiency and latency (block L)
# ---------------------------------------------------------------------------


def latency_root() -> Path:
    from nmu import paths

    return paths.ckpt_dir() / "L"


def latency(
    source: str,
    method: str,
    *,
    flip_id: str,
    repair: str = "none",
    p: str | float | None = None,
    design: dict | None = None,
    region: str = "all",
    retries: int = 10,
    wait_s: float = 60.0,
    hooks: Hooks | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> dict:
    """Parameters, FLOPs, ONNX size and latency of one architecture (``latency(arch)``).

    ``method="none"``: the unmerged source. Quantized models (simulated) get the
    efficiency numbers only. If another process uses the GPU (``lat_gpu_busy``), wait
    ``wait_s`` and measure again, at most ``retries`` times, then fail.
    Output: ``ckpt_dir()/L/<architecture id>/metrics.json`` and ``DONE``.
    """
    import nmu.eval as ne

    hooks = hooks or Hooks()
    if method == "none":
        arch, get_model = source, (lambda: resolve(source))
    else:
        value = None if method in ids.QUANT else rat.value(ids.model_of(source), p)
        pt = Point(source, method, repair, value, design, region)
        arch = pt.id
        if point_done(pt) and (k_root() / pt.id / "model.pt").is_file():
            path = k_root() / pt.id / "model.pt"
            get_model = lambda: path
        else:
            get_model = lambda: _compress(pt, flip_id, hooks)[0]  # made in memory, not saved
    folder = latency_root() / arch
    record = {"arch": arch, "source": source, "method": method}
    if (folder / "DONE").is_file() and (folder / "metrics.json").is_file():
        return json.loads((folder / "metrics.json").read_text())
    _clean(folder, ("DONE", "metrics.json", "metrics.json.tmp"))
    model = get_model()
    metrics = {**record, **ne.efficiency(model)}
    if method not in ids.QUANT:
        runs = {} if hooks.lat_runs is None else {"runs": hooks.lat_runs,
                                                   "warmup": max(1, hooks.lat_runs // 6)}
        for attempt in range(retries + 1):
            gpu = ne.latency(model, "gpu", **runs)
            metrics["lat_gpu_attempts"] = attempt + 1
            if not gpu["lat_gpu_busy"] or hooks.allow_busy:
                break
            if attempt == retries:
                raise RuntimeError(
                    f"The GPU stayed busy (another process used {gpu['lat_gpu_other_pct']:.0f}%"
                    f" of it) after {retries} retries {wait_s:g} s apart. Free the GPU, then "
                    "run the job again."
                )
            sleep(wait_s)
        metrics.update(gpu)
        metrics.update(ne.latency(model, "cpu", **runs))
    ne.save_metrics(metrics, folder / "metrics.json")
    (folder / "DONE").write_text("ok\n")
    return metrics


# ---------------------------------------------------------------------------
# Command-line test hooks, shared by the scripts
# ---------------------------------------------------------------------------


def add_hook_args(parser) -> None:
    """Test hooks of every ``pipeline_*.py`` script (never set in queue jobs)."""
    g = parser.add_argument_group("test hooks (never for results)")
    g.add_argument("--limit", type=int, default=None, help="first N images of every view")
    g.add_argument("--batch", type=int, default=32, help="evaluation batch (default 32)")
    g.add_argument("--calib-n", type=int, default=512, help="calibration images (default 512)")
    g.add_argument("--recover-epochs", type=int, default=5)
    g.add_argument("--recover-batch", type=int, default=16)
    g.add_argument("--workers", type=int, default=None)
    g.add_argument("--unlearn-batch", type=int, default=16)
    g.add_argument("--config-dir", type=Path, default=None, help="tuned unlearning settings")
    g.add_argument("--data", default=None, help="UnlearnData fields as JSON (test views)")
    g.add_argument("--hparams", default=None, help="override of the tuned setting, JSON")
    g.add_argument("--ratios-file", type=Path, default=None, help="instead of ratios.yaml")
    g.add_argument("--lat-runs", type=int, default=None, help="latency runs (default 300)")
    g.add_argument("--allow-busy", action="store_true", help="keep latency on a busy GPU")


def hooks_from(args) -> Hooks:
    import os

    if args.ratios_file is not None:
        os.environ[rat.ENV] = str(args.ratios_file)
    return Hooks(
        limit=args.limit, batch=args.batch, calib_n=args.calib_n,
        recover_epochs=args.recover_epochs, recover_batch=args.recover_batch,
        workers=args.workers, unlearn_batch=args.unlearn_batch, config_dir=args.config_dir,
        data=json.loads(args.data) if args.data else None,
        hparams=json.loads(args.hparams) if args.hparams else None,
        lat_runs=getattr(args, "lat_runs", None), allow_busy=getattr(args, "allow_busy", False),
    )  # fmt: skip


def run_main(fn: Callable[[], int]) -> int:
    """Run a script body: known input errors exit with code 1 and a short message."""
    import sys

    try:
        return fn()
    except (ValueError, FileNotFoundError, RuntimeError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
