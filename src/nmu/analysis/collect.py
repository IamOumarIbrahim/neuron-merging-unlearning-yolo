"""Collect every logged run into one tidy table, and list the expected jobs still missing.

``collect(root)`` walks the data root (read only) and returns one row per finished
model and evaluation:

==================================  ==============================================
``runs/T/<T id>/``                  training (``run_log.json``, ``metrics.json``);
                                    its evaluations ``eval-<flip id>/`` and ``eval-clean/``
``checkpoints/A/<A id>/``           unlearned model with its evaluation
``checkpoints/K/<K id>/eval-*/``    compressed model (``report.json``) and evaluations;
                                    recovery log in ``runs/K/<K id>/run_log.json``
``checkpoints/U/<U id>/eval-*/``    M→U model (unlearned after compression)
``checkpoints/L/<arch>/``           parameters, FLOPs, size and latency (block L)
==================================  ==============================================

A model with no finished evaluation still gets one row (training or compression
only). A row's key is (``id``, ``eval``). Two folders that record the same key (a run
copied or re-run after a crash) keep the newest (time of its ``DONE`` file), and the
other one is logged.

``missing(jobs, root)`` checks the outputs of every expected job (from the block
generators) and returns the jobs whose outputs are not all finished, with their state
in the queue database (opened read only).
"""

from __future__ import annotations

import json
import math
import re
import sqlite3
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import yaml

from nmu.pipelines import ids

BLOCK_FILES = ("T", "A", "B", "C", "D", "L")
METHODS = ("ft", "neggrad_plus", "scrub", "ssd")

# Shares in [0, 1] that are reported in percentage points (column name + "_pts").
SHARES = (
    "test_map", "test_map50", "val_map", "val_map50", "test_tcr_pair", "test_wrong_rate",
    "forget_blp", "forget_missed", "forget_map50_bad", "forget_map50_true",
)  # fmt: skip
PLAIN = (
    "test_boxes", "forget_boxes", "mem_auc", "mem_forget_loss", "mem_control_loss",
    "agree_f1_raw", "agree_f1_cref", "params", "gflops", "params_fused", "gflops_fused",
    "onnx_mb", "lat_gpu_ms", "lat_gpu_iqr_ms", "lat_cpu_ms", "lat_cpu_iqr_ms", "eval_seconds",
)  # fmt: skip
METRICS = tuple(f"{k}_pts" for k in SHARES) + PLAIN

ID_COLUMNS = (
    "id", "eval", "kind", "block", "model", "role", "source", "source_role", "flip_type",
    "rate", "seed", "method", "setting", "ft_epochs", "compression", "repair", "variant", "p",
    "ratio_label", "design", "g", "region", "pipeline", "recovery", "recovery_view",
)  # fmt: skip
TIME_COLUMNS = (
    "train_val_map_pts", "params_before", "params_after", "removed_channel_share",
    "compress_wall_s", "recover_wall_s", "recover_energy_kwh", "wall_s", "energy_kwh",
    "method_wall_s", "method_energy_kwh", "retrain_wall_s", "retrain_energy_kwh",
    "time_ratio", "energy_ratio",
)  # fmt: skip
PATH_COLUMNS = ("eval_dir", "ref_raw", "ref_cref", "finished")
COLUMNS = ID_COLUMNS + METRICS + TIME_COLUMNS + PATH_COLUMNS

# --- IDs -------------------------------------------------------------------------

_VIEW = r"[a-z]+(?:_r\d{2})?_s\d+"
_FLIP = r"[a-z]+_r\d{2}_s\d+"


def _t_pattern(p: str = "") -> str:
    return rf"T-(?P<{p}model>[A-Za-z0-9]+)-(?P<{p}view>{_VIEW})-e(?P<{p}epochs>\d+)"


def _a_pattern(p: str = "") -> str:
    return (rf"A-(?P<{p}amodel>[A-Za-z0-9]+)-(?P<{p}flip>{_FLIP})-"
            rf"(?:ft-ep(?P<{p}ep>\d+)|(?P<{p}umethod>[a-z_]+)-sel)")  # fmt: skip


T_RE = re.compile(_t_pattern())
A_RE = re.compile(_a_pattern())
_SRC = rf"(?P<source>{_t_pattern('t_')}|{_a_pattern('a_')})"
K_RE = re.compile(
    rf"K-{_SRC}-(?:(?P<quant>int8|int4)|(?P<cmethod>[a-z_]+)-(?P<repair>ar|calib|none)"
    rf"-p(?P<pp>\d{{2}})(?:-(?P<dtype>G1|G2)g(?P<g>\d+))?(?:-(?P<region>backbone|neck|head))?)"
    rf"(?:-rec-(?P<rec>{_VIEW}))?"
)
U_RE = re.compile(r"U-(?P<u>[a-z_]+)-(?P<k>K-.+)")


def _view_info(view: str) -> dict:
    """``confusion_r10_s3`` / ``retain_r10_s3`` / ``clean_s1`` -> role, flip type, rate, seed."""
    m = re.fullmatch(r"([a-z]+)(?:_r(\d{2}))?_s(\d+)", view)
    if not m:
        raise ValueError(f"{view!r} is not a view name.")
    kind, rate, seed = m[1], m[2], int(m[3])
    role = {"retain": "retrain", "clean": "clean"}.get(kind, "original")
    return {"role": role, "flip_type": kind if role == "original" else None,
            "rate": int(rate) if rate else None, "seed": seed}  # fmt: skip


def parse_id(model_id: str) -> dict:
    """A model ID (T-, A-, K- or U-) -> its columns. ``ValueError`` if it does not parse."""
    if m := T_RE.fullmatch(model_id):
        out = {"kind": "T", "model": m["model"], **_view_info(m["view"])}
        return out
    if m := A_RE.fullmatch(model_id):
        flip_type, rate, seed = ids.parse_flip(m["flip"])
        ep = m["ep"]
        return {"kind": "A", "model": m["amodel"], "role": "unlearned", "flip_type": flip_type,
                "rate": rate, "seed": seed, "method": "ft" if ep else m["umethod"],
                "setting": f"ep{ep}" if ep else "sel", "ft_epochs": int(ep) if ep else None}  # fmt: skip
    if m := K_RE.fullmatch(model_id):
        src = parse_id(m["source"])
        out = {**src, "kind": "K", "role": "compressed", "source": m["source"],
               "source_role": src["role"]}  # fmt: skip
        if m["quant"]:
            out.update(compression=m["quant"], repair="none", variant=m["quant"])
        else:
            out.update(compression=m["cmethod"], repair=m["repair"], p=int(m["pp"]) / 100,
                       variant=f"{m['cmethod']}-{m['repair']}")  # fmt: skip
        if m["dtype"]:
            out.update(design=m["dtype"], g=int(m["g"]))
        out["region"] = m["region"] or "all"
        rec = m["rec"]
        out["recovery"] = rec is not None
        if rec is not None:
            own = src["flip_type"] is not None and rec == ids.flip_id(
                src["flip_type"], src["rate"], src["seed"])
            out["recovery_view"] = "own" if own else ("retain" if rec.startswith("retain") else rec)
        out["pipeline"] = {"retrain": "RM", "original": "OM", "unlearned": "UM"}.get(src["role"])
        return out
    if m := U_RE.fullmatch(model_id):
        k = parse_id(m["k"])
        if k["kind"] != "K":
            raise ValueError(f"{model_id!r}: {m['k']} is not a compressed-model ID.")
        return {**k, "kind": "U", "role": "mu", "method": m["u"], "setting": "sel",
                "ft_epochs": None, "source": m["k"], "source_role": "compressed",
                "pipeline": "MU"}  # fmt: skip
    raise ValueError(f"{model_id!r} is not a model ID (T-, A-, K- or U-).")


def retrain_id(model: str, rate: int, seed: int, epochs: int = 100) -> str:
    return ids.train_id(model, f"retain_r{int(rate):02d}_s{int(seed)}", epochs)


# --- Files -----------------------------------------------------------------------


def data_root() -> Path:
    from nmu import paths

    return paths.data_root()


def _json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _num(value) -> float:
    if value is None or isinstance(value, (dict, list, str)):
        return math.nan
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def _mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return math.nan


def _runlog(folder: Path) -> tuple[float, float]:
    """(wall seconds, energy kWh) totals of a ``run_log.json``; NaN when missing."""
    log = _json(folder / "run_log.json") or {}
    return _num(log.get("wall_s_total")), _num(log.get("energy_kwh_total"))


def metric_values(record: dict) -> dict:
    """The metric columns of one ``metrics.json``. Shares become points (× 100).

    Agreement: ``agree_f1_raw`` is always the agreement with the plain retraining model.
    Evaluations of blocks T and A store it as ``agree_f1``; the steps of blocks B, C and D
    store ``agree_f1_raw`` and, against the compressed retraining model, ``agree_f1``
    (here ``agree_f1_cref``).
    """
    rec = dict(record)
    if "refs" in rec or "agree_f1_raw" in rec:
        rec["agree_f1_cref"] = rec.pop("agree_f1", None)
    else:
        rec["agree_f1_raw"] = rec.pop("agree_f1", None)
    out = {f"{k}_pts": 100.0 * _num(rec.get(k)) for k in SHARES}
    out.update({k: _num(rec.get(k)) for k in PLAIN})
    return out


def _ratio_label(model: str, p, ratios: dict) -> str | None:
    entry = ratios.get(model) or {}
    if p is None or (isinstance(p, float) and math.isnan(p)) or "mild" not in entry:
        return None
    labels = [k for k in ("mild", "strong") if abs(float(entry[k]) - float(p)) < 1e-9]
    return ",".join(labels) or None


def read_ratios(path: Path | None = None) -> dict:
    """``configs/experiments/ratios.yaml`` (or ``path``), ``{}`` when it does not exist."""
    if path is None:
        from nmu.pipelines import ratios as rat

        path = rat.path()
    path = Path(path)
    return (yaml.safe_load(path.read_text()) or {}) if path.is_file() else {}


# --- Scanning --------------------------------------------------------------------


class Scan:
    """One pass over the data root. ``rows`` holds dicts, ``log`` the messages."""

    def __init__(self, root: Path, ratios: dict, log: Callable[[str], None]):
        self.root = Path(root)
        self.ratios = ratios
        self.log = log
        self.rows: list[dict] = []

    def rel(self, path: Path) -> str:
        return path.relative_to(self.root).as_posix()

    def add(self, model_id: str, base: dict, folder: Path) -> None:
        """One row per finished evaluation of the model in ``folder`` (or one row without)."""
        evals = sorted(e for e in folder.glob("eval-*") if (e / "DONE").is_file())
        done = 0
        for e in evals:
            record = _json(e / "metrics.json")
            if record is None:
                self.log(f"skip {self.rel(e)}: DONE but no readable metrics.json")
                continue
            if record.get("eval_limit") not in (None, 0):
                self.log(f"skip {self.rel(e)}: limited evaluation ({record['eval_limit']} images)")
                continue
            if record.get("model") not in (None, model_id):
                self.log(f"note {self.rel(e)}: records model {record['model']}")
            refs = record.get("refs") or {}
            self._row(model_id, base, e.name[len("eval-"):], metric_values(record), {
                "eval_dir": self.rel(e), "finished": _mtime(e / "DONE"),
                "ref_raw": refs.get("agree_f1_raw", record.get("ref") or record.get("ref_run")),
                "ref_cref": refs.get("agree_f1"),
            })  # fmt: skip
            done += 1
        if done == 0:
            self._row(model_id, base, None, {}, {"finished": _mtime(folder / "DONE")})

    def _row(self, model_id: str, base: dict, eval_name, metrics: dict, extra: dict) -> None:
        row = {"id": model_id, "eval": eval_name, **parse_id(model_id), **base, **metrics, **extra}
        if row.get("flip_type") is None and eval_name and re.fullmatch(_FLIP, eval_name):
            # A retraining model (or a compressed one) takes the flip type of its evaluation.
            row["flip_type"] = ids.parse_flip(eval_name)[0]
        row["ratio_label"] = _ratio_label(row["model"], row.get("p"), self.ratios)
        self.rows.append(row)

    def recorded(self, folder: Path, *files_keys: tuple[str, str]) -> str:
        """The ID a folder records about itself (else its name)."""
        for name, key in files_keys:
            value = (_json(folder / name) or {}).get(key)
            if isinstance(value, str) and value:
                if value != folder.name:
                    self.log(f"note {self.rel(folder)}: records the ID {value}")
                return value
        return folder.name

    def finished(self, folder: Path) -> bool:
        return (folder / "DONE").is_file()

    def parse_or_log(self, model_id: str, folder: Path) -> bool:
        try:
            parse_id(model_id)
            return True
        except ValueError:
            self.log(f"skip {self.rel(folder)}: {model_id} is not a model ID")
            return False

    # -- per kind --

    def training(self) -> None:
        for folder in sorted((self.root / "runs" / "T").glob("T-*")):
            if not self.finished(folder):
                continue
            model_id = self.recorded(folder, ("run_log.json", "run_id"))
            if not self.parse_or_log(model_id, folder):
                continue
            wall, energy = _runlog(folder)
            m = _json(folder / "metrics.json") or {}
            base = {"block": "T", "wall_s": wall, "energy_kwh": energy,
                    "train_val_map_pts": 100.0 * _num(m.get("metrics/mAP50-95(B)"))}  # fmt: skip
            self.add(model_id, base, folder)

    def unlearned(self) -> None:
        for folder in sorted((self.root / "checkpoints" / "A").glob("A-*")):
            if not self.finished(folder):
                continue
            model_id = self.recorded(folder, ("unlearn.json", "run_id"))
            if not self.parse_or_log(model_id, folder):
                continue
            record = _json(folder / "metrics.json") or {}
            if record.get("eval_limit") not in (None, 0):
                self.log(f"skip {self.rel(folder)}: limited evaluation")
                continue
            info = _json(folder / "unlearn.json") or record
            base = {"block": "A", "wall_s": _num(info.get("wall_s")),
                    "energy_kwh": _num(info.get("energy_kwh"))}  # fmt: skip
            evaluated = bool(record.get("evaluated"))
            metrics = metric_values(record) if evaluated else {}
            extra = {"finished": _mtime(folder / "DONE"), "ref_raw": record.get("ref"),
                     "eval_dir": self.rel(folder) if evaluated else None}  # fmt: skip
            self._row(model_id, base, record.get("flip_id") if evaluated else None, metrics, extra)

    def compressed(self) -> None:
        for kind in ("K", "U"):
            for folder in sorted((self.root / "checkpoints" / kind).glob(f"{kind}-*")):
                if not self.finished(folder):
                    continue
                if kind == "K":
                    model_id = self.recorded(folder, ("report.json", "id"))
                else:
                    model_id = self.recorded(folder, ("pipeline.json", "id"),
                                             ("unlearn.json", "run_id"))  # fmt: skip
                if not self.parse_or_log(model_id, folder):
                    continue
                self.add(model_id, self._compressed_base(kind, model_id, folder), folder)

    def _compressed_base(self, kind: str, model_id: str, folder: Path) -> dict:
        if kind == "U":
            info = _json(folder / "unlearn.json") or {}
            return {"block": "C", "wall_s": _num(info.get("wall_s")),
                    "energy_kwh": _num(info.get("energy_kwh"))}  # fmt: skip
        report = _json(folder / "report.json") or {}
        comp = _num(report.get("wall_s"))
        base = {"params_before": _num(report.get("params_before")),
                "params_after": _num(report.get("params_after")),
                "removed_channel_share": _num(report.get("removed_share")),
                "compress_wall_s": comp}  # fmt: skip
        if "recover" in report:
            rec_wall, rec_energy = _runlog(self.root / "runs" / "K" / model_id)
            if math.isnan(rec_wall):
                rec_wall = _num((report.get("recover") or {}).get("wall_s"))
            base.update(recover_wall_s=rec_wall, recover_energy_kwh=rec_energy,
                        wall_s=comp + rec_wall)  # fmt: skip
        else:
            base["wall_s"] = comp
        # Compression runs on the CPU and logs no GPU energy, so energy_kwh stays NaN.
        return base

    def efficiency(self) -> None:
        for folder in sorted((self.root / "checkpoints" / "L").glob("*")):
            if not self.finished(folder):
                continue
            record = _json(folder / "metrics.json")
            if record is None:
                self.log(f"skip {self.rel(folder)}: DONE but no metrics.json")
                continue
            arch = record.get("arch") or folder.name
            if not self.parse_or_log(arch, folder):
                continue
            self._row(arch, {"block": "L"}, "efficiency", metric_values(record),
                      {"eval_dir": self.rel(folder), "finished": _mtime(folder / "DONE")})


ABS_PATH = re.compile(r"(^|[\s,;\"'])(/|~/|[A-Za-z]:\\)")


def has_absolute_path(df: pd.DataFrame) -> bool:
    """True if any text cell looks like an absolute path."""
    for col in df.columns:
        if df[col].dtype.kind in "OUST" or str(df[col].dtype) in ("string", "str"):
            values = df[col].dropna().astype(str)
            if values.map(lambda v: bool(ABS_PATH.search(v))).any():
                return True
    return False


def _dedupe(df: pd.DataFrame, log: Callable[[str], None]) -> pd.DataFrame:
    """Keep the newest row per (``id``, ``eval``) and log the others."""
    key = ["id", "eval"]
    df = df.sort_values("finished", kind="stable", na_position="first")
    dup = df.duplicated(key, keep="last")
    for _, row in df[dup].iterrows():
        log(f"duplicate {row['id']} eval={row['eval']}: kept the newest, dropped "
            f"{row['eval_dir'] or row['id']}")  # fmt: skip
    return df[~dup]


def _block_of(df: pd.DataFrame, blocks_of: dict[str, str]) -> pd.Series:
    """The block(s) of each compressed row, from the expected jobs that make the model."""
    known = df["id"].map(blocks_of)
    return known.where(known.notna(), df["block"])


def _chain(df: pd.DataFrame) -> pd.DataFrame:
    """Method time and energy: every step after training (training itself for T rows).

    K of an A source adds the unlearning; U adds the compression (and recovery) of its
    K model. A part that was not measured makes the energy NaN, never zero.
    """
    own = df.drop_duplicates("id").set_index("id")[["kind", "source", "wall_s", "energy_kwh"]]

    def total(model_id: str, col: str, top: bool) -> float:
        if model_id not in own.index:
            return math.nan
        row = own.loc[model_id]
        if row["kind"] == "T":
            return row[col] if top else 0.0
        here = row[col]
        if row["kind"] in ("K", "U"):
            return here + total(row["source"], col, False)
        return here

    df = df.copy()
    df["method_wall_s"] = [total(i, "wall_s", True) for i in df["id"]]
    df["method_energy_kwh"] = [total(i, "energy_kwh", True) for i in df["id"]]
    return df


def _ratios_to_retrain(df: pd.DataFrame) -> pd.DataFrame:
    """Time and energy ratios: method / retraining of the same model, rate and seed."""
    t = df[(df["kind"] == "T") & (df["role"] == "retrain")].drop_duplicates("id")
    wall = dict(zip(t["id"], t["wall_s"], strict=True))
    energy = dict(zip(t["id"], t["energy_kwh"], strict=True))
    keys = [
        retrain_id(m, r, s) if pd.notna(r) and pd.notna(s) and isinstance(m, str) else None
        for m, r, s in zip(df["model"], df["rate"], df["seed"], strict=True)
    ]
    df = df.copy()
    df["retrain_wall_s"] = [wall.get(k, math.nan) for k in keys]
    df["retrain_energy_kwh"] = [energy.get(k, math.nan) for k in keys]
    df["time_ratio"] = df["method_wall_s"] / df["retrain_wall_s"]
    df["energy_ratio"] = df["method_energy_kwh"] / df["retrain_energy_kwh"]
    return df


def collect(
    root: Path | None = None,
    *,
    ratios: dict | None = None,
    blocks_of: dict[str, str] | None = None,
    log: Callable[[str], None] = print,
) -> pd.DataFrame:
    """The tidy table of every finished run (columns ``COLUMNS``, sorted by key)."""
    root = Path(root) if root is not None else data_root()
    scan = Scan(root, read_ratios() if ratios is None else ratios, log)
    scan.training()
    scan.unlearned()
    scan.compressed()
    scan.efficiency()
    df = pd.DataFrame(scan.rows, columns=list(COLUMNS))
    if df.empty:
        return df
    df = _dedupe(df, log)
    df["block"] = _block_of(df, blocks_of or {})
    df = _chain(df)
    df = _ratios_to_retrain(df)
    for col in ("rate", "seed", "ft_epochs", "g"):
        df[col] = df[col].astype("Int64")
    for col in ("recovery",):
        df[col] = df[col].astype("boolean")
    df = df.sort_values(["kind", "id", "eval"], kind="stable", na_position="first")
    return df[list(COLUMNS)].reset_index(drop=True)


# --- Expected jobs and their outputs ---------------------------------------------


def expected_jobs(config_dir: Path | None = None) -> list:
    """Every job of blocks T, A, B, C, D and L, from the block generators."""
    from nmu import paths
    from nmu.queue.blocks import load_block

    folder = Path(config_dir) if config_dir else paths.repo_root() / "configs" / "experiments"
    jobs = []
    for name in BLOCK_FILES:
        jobs += load_block(folder / f"{name}.yaml")
    return jobs


def _flag(cmd: list[str], name: str, default=None):
    return cmd[cmd.index(name) + 1] if name in cmd else default


class Unresolved(Exception):
    """A job's output needs mild or strong, and the ratio rule has not decided them."""


def _value(model: str, text: str, ratios: dict) -> float:
    if text in ids.SYMBOLIC:
        entry = ratios.get(model) or {}
        if text not in entry:
            raise Unresolved(f"{text} of {model} is not decided yet")
        return float(entry[text])
    return float(text)


def job_outputs(job, ratios: dict) -> list[str]:
    """What a job writes, as markers relative to the data root (``DONE`` files) or
    ``configs/...#key`` for the tracked config files. ``Unresolved`` when the outputs
    depend on a ratio the rule has not decided yet."""
    from nmu.pipelines import bcdl

    cmd = list(job.cmd)
    script = Path(cmd[3]).name if len(cmd) > 3 else ""
    f = lambda name, default=None: _flag(cmd, name, default)
    if script == "train.py":
        return [f"runs/T/{f('--run-id')}/DONE"]
    if script == "pipeline_eval.py":
        return [f"runs/T/{f('--run-id')}/eval-{f('--flip-id') or 'clean'}/DONE"]
    if script == "unlearn_tune.py":
        flip_type = ids.parse_flip(f("--flip-id"))[0]
        model = ids.model_of(f("--model"))
        return [f"configs/unlearn/{model}-{flip_type}.yaml#{f('--method')}"]
    if script == "unlearn.py":
        return [f"checkpoints/A/{f('--run-id')}/DONE"]
    if script == "pipeline_ratio_rule.py":
        return [f"configs/experiments/ratios.yaml#{f('--model')}"]
    if script == "pipeline_projection.py":
        return [f"checkpoints/D/projection/{f('--unit')}.DONE"]
    if script == "pipeline_latency.py":
        source, method = f("--source"), f("--method")
        if method == "none":
            return [f"checkpoints/L/{source}/DONE"]
        model = ids.model_of(source)
        p = None if method in ids.QUANT else _value(model, f("--p"), ratios)
        kid = ids.k_id(source, method, f("--repair", "none"), p,
                       design=ids.parse_design(f("--design")), region=f("--region", "all"))  # fmt: skip
        return [f"checkpoints/L/{kid}/DONE"]
    if script == "pipeline_order.py":
        model, flip = ids.parse_unit(f("--unit"))
        p = _value(model, f("--ratio"), ratios)
        rec = ids.retain_view(flip) if "--recover" in cmd else None
        method, repair, pipe = f("--method"), f("--repair", "ar"), f("--pipeline")
        source = {"RM": ids.train_id(model, ids.retain_view(flip)),
                  "OM": ids.train_id(model, flip)}.get(pipe)  # fmt: skip
        if pipe == "UM":
            source = ids.unlearned_id(model, flip, f("--unlearn"))
        if pipe == "MU":
            kid = ids.k_id(ids.train_id(model, flip), method, repair, p, rec=rec)
            return [f"checkpoints/U/{ids.mu_id(f('--unlearn'), kid)}/eval-{flip}/DONE"]
        return [f"checkpoints/K/{ids.k_id(source, method, repair, p, rec=rec)}/eval-{flip}/DONE"]
    if script == "pipeline_compress.py":
        source, flip, method = f("--source"), f("--flip-id"), f("--method")
        model = ids.model_of(source)
        full_at, other = f("--full-at", "all"), f("--other-parts")
        ms: set[float] = set()
        if full_at == "ms":
            ms = {_value(model, "mild", ratios), _value(model, "strong", ratios)}
        out = []
        for ptext, setting in bcdl.point_list(cmd):
            p = None if ptext is None else _value(model, ptext, ratios)
            design, region = None, "all"
            if setting is not None and setting.startswith("G"):
                design = ids.parse_design(setting)
            elif setting is not None:
                region = setting
            kid = ids.k_id(source, method, f("--repair"), p, design=design, region=region,
                           rec=f("--recover-view"))  # fmt: skip
            is_ms = p is not None and setting is None and any(abs(p - x) < 1e-9 for x in ms)
            evaluated = full_at == "all" or (full_at == "ms" and is_ms) or bool(other)
            out.append(f"checkpoints/K/{kid}/{f'eval-{flip}/' if evaluated else ''}DONE")
        return out
    raise ValueError(f"Job {job.id}: unknown script {script!r}.")


def output_done(marker: str, root: Path, repo: Path, ratios: dict) -> bool:
    """Is one output marker of ``job_outputs`` finished?"""
    if "#" not in marker:
        return (root / marker).is_file()
    file, key = marker.split("#", 1)
    if file == "configs/experiments/ratios.yaml":
        entry = ratios.get(key) or {}
        return "mild" in entry and "strong" in entry
    data = yaml.safe_load((repo / file).read_text()) if (repo / file).is_file() else None
    return bool(((data or {}).get("methods") or {}).get(key))


def queue_rows(db: Path | None = None) -> dict[str, dict]:
    """Rows of the live queue database, opened read only (``{}`` when it does not exist)."""
    from nmu.queue.store import QueueStore

    db = Path(db) if db is not None else data_root() / "queue" / "queue.sqlite"
    if not db.is_file():
        return {}
    store = QueueStore.__new__(QueueStore)  # no __init__: it would run CREATE TABLE
    store.path = db
    store._db = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=30)
    store._db.row_factory = sqlite3.Row
    try:
        return {r["id"]: r for r in store.list()}
    finally:
        store.close()


def job_blocks(jobs: list) -> dict[str, str]:
    """Job ID -> its block(s), ``B;D`` for the jobs that blocks B and D share."""
    out: dict[str, set[str]] = {}
    for j in jobs:
        out.setdefault(j.id, set()).add(j.block)
    return {k: ";".join(sorted(v)) for k, v in out.items()}


def model_blocks(jobs: list, ratios: dict) -> dict[str, str]:
    """Compressed-model ID -> the block(s) of the jobs that make or evaluate it."""
    out: dict[str, set[str]] = {}
    for j in jobs:
        try:
            markers = job_outputs(j, ratios)
        except Unresolved:
            continue
        for marker in markers:
            m = re.match(r"checkpoints/(?:K|U)/([^/]+)/", marker)
            if m:
                out.setdefault(m[1], set()).add(j.block)
    return {k: ";".join(sorted(v)) for k, v in out.items()}


def missing(
    jobs: list,
    root: Path | None = None,
    *,
    ratios: dict | None = None,
    repo: Path | None = None,
    queue: dict[str, dict] | None = None,
) -> pd.DataFrame:
    """Every expected job whose outputs are not all finished, with its queue state."""
    from nmu import paths
    from nmu.queue.blocks import group_of

    root = Path(root) if root is not None else data_root()
    repo = Path(repo) if repo is not None else paths.repo_root()
    ratios = read_ratios() if ratios is None else ratios
    queue = queue_rows() if queue is None else queue
    blocks = job_blocks(jobs)
    rows, seen = [], set()
    for j in jobs:
        if j.id in seen:
            continue
        seen.add(j.id)
        try:
            markers = job_outputs(j, ratios)
            done = [output_done(m, root, repo, ratios) for m in markers]
            reason = "" if all(done) else "output not finished"
            first = next((m for m, d in zip(markers, done, strict=True) if not d), "")
        except Unresolved as err:
            markers, done, reason, first = [], [], str(err), ""
        if markers and all(done):
            continue
        q = queue.get(j.id) or {}
        try:
            group = group_of(j.block, j.id)
        except ValueError:
            group = ""
        rows.append({
            "job_id": j.id, "block": blocks[j.id], "group": group,
            "queue_status": q.get("status", "not in queue"), "attempts": q.get("attempts"),
            "outputs_done": sum(done), "outputs_total": len(markers),
            "first_missing": first, "reason": reason, "est_hours": j.est_hours,
        })  # fmt: skip
    cols = ["job_id", "block", "group", "queue_status", "attempts", "outputs_done",
            "outputs_total", "first_missing", "reason", "est_hours"]  # fmt: skip
    return pd.DataFrame(rows, columns=cols)
