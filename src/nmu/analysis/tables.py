"""The result tables of ``results/`` (spec Sections 4, 9.8, 11 and 12), from the tidy table.

==============================  ============================================================
``headline_<model>.csv``        spec Section 11 table at the headline setting: mean and 95%
                                t-interval over seeds per cell
``hypotheses.csv``              one ``hypothesis`` row per hypothesis of spec Section 4 with
                                its decision, and the ``component`` and ``secondary`` rows
                                (per model, method, ratio) it is built from
``relapse.csv``                 relapse of spec 9.8 per model, flip set, method, compression
``mechanism.csv``               removed-update share (projection report) and relapse, H3.3
``curves_*.csv``                long-format figure inputs: group columns, then ``metric``,
                                ``mean``, ``ci_low``, ``ci_high``, ``n``
``single_model_ci.csv``         image-level bootstrap interval of test mAP50-95 per headline
                                model (only with the mAP bootstrap)
==============================  ============================================================

Decisions (``supported``, ``not supported``, ``inconclusive``):

* A component with fewer complete seed pairs than planned is ``inconclusive``.
* Tests: ``supported`` when the (Holm-adjusted) p-value is below 0.05 and any extra
  condition holds, else ``not supported``.
* Intervals only (H1.4, H3.2, H3.3, H3.4): ``supported`` when the 95% interval lies on the
  hypothesis side, ``not supported`` when it lies wholly on the other side (H1.4, H3.4) or
  does not (H3.2, H3.3: ρ > 0 with the interval above 0), else ``inconclusive``.
* A hypothesis row combines its components with the rule in its ``setting`` column and
  copies the numbers of the component that decides it.
"""

from __future__ import annotations

import hashlib
import math
import zlib
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from nmu.analysis import stats as S
from nmu.analysis.collect import COLUMNS, has_absolute_path

MODELS = ("yolov8n", "yolo11n")
METHODS = ("ft", "neggrad_plus", "scrub", "ssd")
METHOD_LABEL = {"ft": "FT", "neggrad_plus": "NegGrad+", "scrub": "SCRUB", "ssd": "SSD"}
HEADLINE = ("confusion", 10)
HEADLINE_SEEDS, OTHER_SEEDS = 5, 3
SWEEP = (0.1, 0.2, 0.3, 0.5, 0.7)
KEY = ["model", "flip_type", "rate", "seed"]
MAP_MARGIN, BLP_MARGIN, H12_DELTA, TIME_LIMIT = 1.0, 2.0, 2.0, 0.10
CURVE_STATS = ["metric", "mean", "ci_low", "ci_high", "n"]

HEADLINE_METRICS = {
    "test_map_pts": "Test mAP50-95", "test_map50_pts": "Test mAP50",
    "forget_blp_pts": "BLP (forget)", "test_tcr_pair_pts": "TCR (test)",
    "mem_auc": "Memorization AUC", "agree_f1_raw": "Agreement", "params": "Params",
    "gflops": "FLOPs", "onnx_mb": "Size", "lat_gpu_ms": "Latency GPU",
    "lat_cpu_ms": "Latency CPU", "time_ratio": "Time ratio",
}  # fmt: skip
EFFICIENCY = ("params", "gflops", "onnx_mb", "lat_gpu_ms", "lat_cpu_ms")
HYP_COLUMNS = [
    "hypothesis", "level", "family", "model", "method", "setting", "metric", "estimate",
    "ci_low", "ci_high", "hb_low", "hb_high", "n_pairs", "n_planned", "test", "statistic",
    "p_value", "p_holm", "margin", "margin_rule", "extra", "decision", "note",
]  # fmt: skip
HYPOTHESES = ("H1.1", "H1.2", "H1.3", "H1.4", "H2", "H3.1", "H3.2", "H3.3", "H3.4")
RELAPSE_COLUMNS = [
    "model", "flip_type", "rate", "seed", "method", "variant", "compression", "repair", "p",
    "ratio_label", "design", "g", "region", "recovery", "recovery_view", "f_o", "f_r", "f_u",
    "f_cu", "f_cr", "f_co", "g_u", "g_uc", "relapse", "gap", "residue_before", "residue_after",
    "id_cu", "id_cr", "dir_o", "dir_r", "dir_u", "dir_cu", "dir_cr",
]  # fmt: skip
MECH_COLUMNS = [
    "model", "flip_type", "rate", "seed", "method", "p", "removed_update_share", "mean_ari",
    "producers", "relapse", "g_u", "g_uc",
]  # fmt: skip
CURVES = {
    "curves_compression": ["model", "flip_type", "rate", "variant", "compression", "repair", "p",
                           "ratio_label", "recovery", "recovery_view"],
    "curves_design": ["model", "flip_type", "rate", "variant", "design", "g", "p"],
    "curves_region": ["model", "flip_type", "rate", "variant", "region", "series"],
    "curves_relapse_p": ["model", "flip_type", "rate", "method", "variant", "p", "ratio_label"],
    "curves_relapse_g": ["model", "flip_type", "rate", "method", "variant", "design", "g"],
    "curves_forget_time": ["model", "flip_type", "rate", "method", "setting", "ft_epochs"],
    "curves_order": ["model", "flip_type", "rate", "pipeline", "method", "variant", "ratio_label",
                     "recovery"],
}  # fmt: skip


# ---------------------------------------------------------------------------
# Reading and selecting
# ---------------------------------------------------------------------------


TEXT = ("id", "eval", "kind", "block", "model", "role", "source", "source_role", "flip_type",
        "method", "setting", "compression", "repair", "variant", "ratio_label", "design",
        "region", "pipeline", "recovery_view", "eval_dir", "ref_raw", "ref_cref")  # fmt: skip


def normalize(df: pd.DataFrame) -> pd.DataFrame:
    """Every tidy column present and typed: text, integers, the recovery flag, numbers."""
    df = df.copy()
    for col in COLUMNS:
        if col not in df:
            df[col] = np.nan
    for col in TEXT:
        df[col] = df[col].astype("string")
    for col in ("rate", "seed", "ft_epochs", "g"):
        df[col] = pd.to_numeric(df[col]).astype("Int64")
    df["recovery"] = df["recovery"].astype("boolean")
    for col in COLUMNS:
        if col not in TEXT and col not in ("rate", "seed", "ft_epochs", "g", "recovery"):
            df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
    return df


def read_tidy(path: Path) -> pd.DataFrame:
    """``results/tidy_runs.csv`` with every column typed (``normalize``)."""
    return normalize(pd.read_csv(path))


def has_label(series: pd.Series, label: str) -> np.ndarray:
    """``ratio_label`` holds ``label`` (``mild``, ``strong`` or ``mild,strong``)."""
    return np.array([label in str(v).split(",") for v in series.fillna("")], dtype=bool)


def _mask(series: pd.Series) -> pd.Series:
    return series.fillna(False).astype(bool)


def _eq(series: pd.Series, value) -> pd.Series:
    if value is None:
        return series.isna()
    return _mask(series == value)


def own_eval(df: pd.DataFrame) -> pd.Series:
    """Rows whose evaluation is the flip set of the row itself (type, rate, seed)."""
    flip = df["flip_type"].astype("string") + "_r" + df["rate"].astype("string").str.zfill(2) + \
        "_s" + df["seed"].astype("string")  # fmt: skip
    return _mask(df["eval"] == flip)


def select(df: pd.DataFrame, own: bool = True, **want) -> pd.DataFrame:
    """Rows with the given column values (``None`` means missing). ``own``: only rows
    evaluated on their own flip set (else every row, evaluated or not)."""
    mask = own_eval(df) if own else pd.Series(True, index=df.index)
    for col, value in want.items():
        mask &= _eq(df[col], value)
    return df[mask]


def compressed(df, *, source_role, variant, p=None, label=None, design=None, region="all",
               recovery=False, recovery_view=None, method=None, kind="K",
               own=True) -> pd.DataFrame:  # fmt: skip
    """Compressed rows: ``p`` (a number) or ``label`` (``mild`` / ``strong``)."""
    out = select(df, own, kind=kind, source_role=source_role, variant=variant, design=design,
                 region=region, recovery=recovery, recovery_view=recovery_view)  # fmt: skip
    if method is not None:
        out = out[out["method"] == method]
    if p is not None:
        out = out[np.isclose(out["p"].astype(float), p)]
    if label is not None:
        out = out[has_label(out["ratio_label"], label)]
    return out


@dataclass
class Ctx:
    """Everything the table builders share."""

    df: pd.DataFrame
    root: Path | None = None                 # data root, for the bootstrap (read only)
    log: Callable[[str], None] = print
    boot_blp: bool = True                    # hierarchical bootstrap of BLP quantities
    boot_map: bool = False                   # hierarchical bootstrap of test mAP (slow)
    n_hier: int = S.N_HIER
    n_pool: int = S.N_SINGLE
    cache_dir: Path | None = None
    _orders: dict = field(default_factory=dict)
    _reps: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.df = normalize(self.df)

    def flip(self, flip_type=HEADLINE[0], rate=HEADLINE[1]) -> pd.DataFrame:
        d = self.df
        return d[(d["flip_type"] == flip_type) & (d["rate"] == rate)]

    # --- bootstrap replicates ---------------------------------------------

    def _index(self, kind: str, key: str, n_items: int) -> np.ndarray:
        rng = np.random.default_rng([S.BOOT_SEED, zlib.crc32(f"{kind}|{key}".encode())])
        return rng.integers(0, n_items, size=(self.n_pool, n_items))

    def reps(self, eval_dir: str, kind: str, key: str) -> np.ndarray:
        """Image-level replicates (points) of BLP (``blp``) or test mAP (``map``) of one
        evaluation. All models with the same ``key`` share the same image resamples."""
        if (eval_dir, kind, key) in self._reps:
            return self._reps[(eval_dir, kind, key)]
        folder = self.root / eval_dir
        if kind == "blp":
            order = self._orders.get(("blp", key))
            order, num, den = S.blp_counts(folder / "boxes.npz", order)
            self._orders[("blp", key)] = order
            if self._orders.get("weights_key") != key:  # keep one seed's weights only
                idx = self._index("blp", key, len(order))
                self._orders["weights"] = np.stack([np.bincount(r, minlength=len(order))
                                                    for r in idx])  # fmt: skip
                self._orders["weights_key"] = key
            out = 100.0 * S.share_pool(num, den, self._orders["weights"])
        elif kind == "map":
            stats = folder / "test_stats.npz"
            order = self._orders.get(("map", key))
            if order is None:
                with np.load(stats) as f:
                    order = f["image_ids"].astype(str).tolist()
                self._orders[("map", key)] = order
            out = 100.0 * self._map_cached(stats, self._index("map", key, len(order)), order, key)
        else:
            raise ValueError(kind)
        self._reps[(eval_dir, kind, key)] = out
        return out

    def _map_cached(self, stats: Path, idx: np.ndarray, order: list[str], key: str) -> np.ndarray:
        if self.cache_dir is None:
            return S.map_pool(stats, idx, order)
        digest = hashlib.sha256(stats.read_bytes()).hexdigest()[:20]
        tag = zlib.crc32(f"{key}|{self.n_pool}|{S.BOOT_SEED}".encode())
        file = Path(self.cache_dir) / f"map-{digest}-{tag:08x}.npy"
        if file.is_file():
            return np.load(file)
        out = S.map_pool(stats, idx, order)
        file.parent.mkdir(parents=True, exist_ok=True)
        np.save(file, out)
        return out


# ---------------------------------------------------------------------------
# Pairs and components
# ---------------------------------------------------------------------------


def _key_text(k) -> str:
    return "/".join(str(x) for x in k)


def join(ctx: Ctx, parts: dict[str, pd.DataFrame], metric: str | dict[str, str],
         what: str) -> pd.DataFrame:  # fmt: skip
    """Join the parts on (model, flip type, rate, seed). Columns ``<name>`` (value) and
    ``<name>_dir`` (evaluation folder). Incomplete pairs are dropped with a log line."""
    frames = []
    for name, part in parts.items():
        m = metric[name] if isinstance(metric, dict) else metric
        p = part.dropna(subset=[m])[KEY + [m, "eval_dir"]]
        dup = p.duplicated(KEY, keep="last")
        if dup.any():
            ctx.log(f"{what}: {name} has {int(dup.sum())} extra rows per seed, kept the last")
            p = p[~dup]
        frames.append(p.rename(columns={m: name, "eval_dir": f"{name}_dir"}).set_index(KEY))
    if not frames:
        return pd.DataFrame()
    allkeys = frames[0].index
    for f in frames[1:]:
        allkeys = allkeys.union(f.index)
    out = pd.concat(frames, axis=1, join="outer").reindex(allkeys)
    complete = out[list(parts)].notna().all(axis=1)
    for k in out.index[~complete]:
        absent = [n for n in parts if pd.isna(out.loc[k, n])]
        ctx.log(f"{what}: dropped incomplete pair {_key_text(k)} (missing {', '.join(absent)})")
    return out[complete].reset_index()


def _hb(ctx: Ctx, pairs: pd.DataFrame, f, kinds: dict[str, str]) -> tuple[float, float]:
    """Hierarchical bootstrap interval of the seed mean of ``f`` (95%)."""
    if pairs.empty or not kinds:
        return math.nan, math.nan
    if any(k == "map" for k in kinds.values()) and not ctx.boot_map:
        return math.nan, math.nan
    if any(k == "blp" for k in kinds.values()) and not ctx.boot_blp:
        return math.nan, math.nan
    if ctx.root is None:
        return math.nan, math.nan
    pools = []
    try:
        for _, row in pairs.iterrows():
            key = f"{row['model']}|{row['flip_type']}_r{int(row['rate']):02d}_s{int(row['seed'])}"
            vals = {n: ctx.reps(row[f"{n}_dir"], k, key) for n, k in kinds.items()}
            pools.append(f(vals))
    except (OSError, KeyError, ValueError) as err:
        ctx.log(f"bootstrap skipped: {err}")
        return math.nan, math.nan
    return S.percentile_ci(S.hier_bootstrap(pools, n=ctx.n_hier))


def component(ctx: Ctx, hyp: str, family: str, model: str, method, setting: str, metric: str,
              pairs: pd.DataFrame, f, n_planned: int, test: str, *, margin=math.nan,
              margin_rule="", kinds: dict[str, str] | None = None, level="component",
              extra="", note="") -> dict:  # fmt: skip
    """One component row: per-seed values ``f(pairs)``, their t-interval and test."""
    d = np.asarray(f({c: pairs[c].to_numpy(dtype=float) for c in pairs.columns
                      if c not in KEY and not c.endswith("_dir")}) if len(pairs) else [],
                   dtype=float)  # fmt: skip
    mean, lo, hi, n = S.t_interval(d)
    hb_lo, hb_hi = _hb(ctx, pairs, f, kinds or {})
    stat, p = math.nan, math.nan
    if test.startswith("one-sided t >"):
        stat, p = S.paired_t(d, float(test.split(">")[1]), "greater")
    elif test.startswith("TOST"):
        p = S.tost(d, margin)
    return {"hypothesis": hyp, "level": level, "family": family, "model": model,
            "method": method, "setting": setting, "metric": metric, "estimate": mean,
            "ci_low": lo, "ci_high": hi, "hb_low": hb_lo, "hb_high": hb_hi, "n_pairs": n,
            "n_planned": n_planned, "test": test, "statistic": stat, "p_value": p,
            "p_holm": math.nan, "margin": margin, "margin_rule": margin_rule, "extra": extra,
            "decision": "", "note": note}  # fmt: skip


# ---------------------------------------------------------------------------
# Margins
# ---------------------------------------------------------------------------


def margins(ctx: Ctx, model: str) -> dict:
    """Equivalence margins of one model (spec 12) from the headline retraining models.

    mAP: seed-to-seed SD of validation mAP50-95 (evaluation ``val_map``; if a seed lacks
    it, the final validation of training for every seed). BLP: SD of forget-set BLP.
    """
    r = ctx.flip()
    r = r[(r["kind"] == "T") & (r["role"] == "retrain") & (r["model"] == model) & own_eval(r)]
    val = r.drop_duplicates("seed")["val_map_pts"]
    source = "evaluation val_map"
    if val.isna().any() or len(val) < HEADLINE_SEEDS:
        t = ctx.df[(ctx.df["kind"] == "T") & (ctx.df["role"] == "retrain") &
                   (ctx.df["model"] == model) & (ctx.df["rate"] == HEADLINE[1])]  # fmt: skip
        val = t.drop_duplicates("id")["train_val_map_pts"]
        source = "training validation mAP"
    sd_map = float(val.std(ddof=1)) if val.notna().sum() >= 2 else math.nan
    blp = r["forget_blp_pts"]
    sd_blp = float(blp.std(ddof=1)) if blp.notna().sum() >= 2 else math.nan
    m_map, rule_map = S.margin_rule(sd_map, MAP_MARGIN)
    m_blp, rule_blp = S.margin_rule(sd_blp, BLP_MARGIN)
    return {"map": m_map, "map_rule": f"{rule_map}, {source}, n={int(val.notna().sum())}",
            "blp": m_blp, "blp_rule": f"{rule_blp}, retraining forget BLP, n={int(blp.notna().sum())}"}  # fmt: skip


# ---------------------------------------------------------------------------
# Hypotheses
# ---------------------------------------------------------------------------


def _retrain(d, own=True):
    return select(d, own, kind="T", role="retrain")


def _original(d, own=True):
    return select(d, own, kind="T", role="original")


def _unl(d, method, own=True):
    return select(d, own, kind="A", method=method, setting="sel")


def hyp_rq1(ctx: Ctx, mg: dict) -> list[dict]:
    rows = []
    h = ctx.flip()
    for model in MODELS:
        d = h[h["model"] == model]
        m = mg[model]
        for u in METHODS:
            pairs = join(ctx, {"u": _unl(d, u), "r": _retrain(d)}, "test_map_pts", f"H1.1 {model} {u}")
            tr = join(ctx, {"t": _unl(d, u)}, "time_ratio", f"H1.1 time {model} {u}")
            time = S.t_interval(tr["t"])[0] if len(tr) else math.nan
            rows.append(component(
                ctx, "H1.1", "RQ1", model, u, "headline, A sel vs retraining", "test_map_pts",
                pairs, lambda v: v["u"] - v["r"], HEADLINE_SEEDS, f"TOST ±{m['map']:.3g}",
                margin=m["map"], margin_rule=m["map_rule"], kinds={"u": "map", "r": "map"},
                extra=f"time_ratio={time:.4g}" if np.isfinite(time) else "time_ratio=NaN",
            ))  # fmt: skip
        for u in METHODS:
            pairs = join(ctx, {"u": _unl(d, u), "r": _retrain(d)}, "forget_blp_pts", f"H1.2 {model} {u}")
            rows.append(component(
                ctx, "H1.2", "RQ1", model, u, "headline, A sel vs retraining", "forget_blp_pts",
                pairs, lambda v: v["u"] - v["r"], HEADLINE_SEEDS, f"one-sided t > {m['blp']:.6g}",
                margin=m["blp"], margin_rule=m["blp_rule"], kinds={"u": "blp", "r": "blp"},
            ))  # fmt: skip
        for p in (0.2, 0.3, 0.5):
            parts = {"fold": compressed(d, source_role="original", variant="fold-ar", p=p),
                     "bn": compressed(d, source_role="original", variant="bn_prune-calib", p=p)}
            pairs = join(ctx, parts, "test_map_pts", f"H1.3 {model} p={p}")
            rows.append(component(
                ctx, "H1.3", "RQ1", model, None, f"p={p:g}, no fine-tune, fold-ar vs bn_prune-calib",
                "test_map_pts", pairs, lambda v: v["fold"] - v["bn"], OTHER_SEEDS,
                "one-sided t > 0", kinds={"fold": "map", "bn": "map"},
            ))  # fmt: skip
        for label in ("mild", "strong"):
            kw = {"source_role": "original", "label": label, "recovery": True, "recovery_view": "own"}
            parts = {"fold": compressed(d, variant="fold-ar", **kw),
                     "bn": compressed(d, variant="bn_prune-calib", **kw)}
            pairs = join(ctx, parts, "test_map_pts", f"H1.3 {model} {label} recovery")
            rows.append(component(
                ctx, "H1.3", "RQ1", model, None, f"{label}, recovery fine-tune, fold-ar vs bn_prune-calib",
                "test_map_pts", pairs, lambda v: v["fold"] - v["bn"], OTHER_SEEDS,
                f"TOST ±{m['map']:.3g}", margin=m["map"], margin_rule=m["map_rule"],
                kinds={"fold": "map", "bn": "map"},
            ))  # fmt: skip
        for p in SWEEP:
            parts = {"c": compressed(d, source_role="original", variant="fold-ar", p=p),
                     "o": _original(d)}
            pairs = join(ctx, parts, "forget_blp_pts", f"H1.4 {model} p={p}")
            rows.append(component(
                ctx, "H1.4", "exploratory", model, None, f"p={p:g}, fold-ar vs original",
                "forget_blp_pts", pairs, lambda v: v["c"] - v["o"], HEADLINE_SEEDS,
                "interval only", margin=m["blp"], margin_rule=m["blp_rule"],
                kinds={"c": "blp", "o": "blp"},
            ))  # fmt: skip
    return rows


def _order_parts(d, u, label, recovery, variant):
    view = "retain" if recovery else None
    kw = {"label": label, "recovery": recovery, "recovery_view": view, "variant": variant}
    mu = compressed(d, source_role="compressed", method=u, kind="U", **kw)
    um = compressed(d, source_role="unlearned", method=u, **kw)
    rm = compressed(d, source_role="retrain", **kw)
    return {"um": um, "mu": mu, "rm": rm}


def hyp_rq2(ctx: Ctx, mg: dict) -> list[dict]:
    rows = []
    h = ctx.flip()
    settings = [("strong", True, "fold-ar", "component"), ("mild", True, "fold-ar", "secondary"),
                ("strong", False, "fold-ar", "secondary"), ("mild", False, "fold-ar", "secondary"),
                ("strong", True, "nm_silu-calib", "secondary")]  # fmt: skip
    for label, rec, variant, level in settings:
        for model in MODELS:
            d = h[h["model"] == model]
            m = mg[model]
            for u in METHODS:
                parts = _order_parts(d, u, label, rec, variant)
                what = f"H2 {model} {u} {label} rec={rec} {variant}"
                setting = f"{variant}, {label}, {'with' if rec else 'no'} recovery"
                pb = join(ctx, parts, "forget_blp_pts", what + " BLP")
                f_blp = lambda v: np.abs(v["um"] - v["rm"]) - np.abs(v["mu"] - v["rm"])
                row = component(ctx, "H2", "RQ2" if level == "component" else "secondary",
                                model, u, setting, "forget_blp_pts", pb, f_blp, HEADLINE_SEEDS,
                                "one-sided t > 0", kinds={"um": "blp", "mu": "blp", "rm": "blp"},
                                level=level)  # fmt: skip
                pm = join(ctx, {"mu": parts["mu"], "um": parts["um"]}, "test_map_pts", what + " mAP")
                tm = component(ctx, "H2", "", model, u, setting, "test_map_pts", pm,
                               lambda v: v["mu"] - v["um"], HEADLINE_SEEDS,
                               f"TOST ±{m['map']:.3g}", margin=m["map"])  # fmt: skip
                row["p_value"] = max(row["p_value"], tm["p_value"]) if not (
                    math.isnan(row["p_value"]) or math.isnan(tm["p_value"])) else math.nan
                row["test"] = (f"one-sided t > 0 on |UM-RM|-|MU-RM| BLP, and TOST ±{m['map']:.3g} "
                               "on mAP MU-UM; p = max of both")
                row["margin"], row["margin_rule"] = m["map"], m["map_rule"]
                row["n_pairs"] = min(row["n_pairs"], tm["n_pairs"])
                row["extra"] = (f"mAP MU-UM={tm['estimate']:.4g} [{tm['ci_low']:.4g}, "
                                f"{tm['ci_high']:.4g}], TOST p={tm['p_value']:.4g}")
                rows.append(row)
    return rows


def hyp_rq3(ctx: Ctx, mg: dict, rel: pd.DataFrame, mech: pd.DataFrame) -> list[dict]:
    rows = []
    hr = rel[(rel["flip_type"] == HEADLINE[0]) & (rel["rate"] == HEADLINE[1])]
    plain = hr[hr["design"].isna() & (hr["region"] == "all") & ~hr["recovery"].fillna(False).astype(bool)]
    f_r = lambda v: (v["cu"] - v["cr"]) - (v["u"] - v["r"])
    kinds = {"u": "blp", "r": "blp", "cu": "blp", "cr": "blp"}
    for model in MODELS:
        m = mg[model]
        pm = plain[plain["model"] == model]
        for u in METHODS:
            sel = pm[(pm["method"] == u) & (pm["variant"] == "fold-ar") &
                     has_label(pm["ratio_label"], "strong")]  # fmt: skip
            pairs = _relapse_pairs(ctx, sel, f"H3.1 {model} {u}")
            rows.append(component(ctx, "H3.1", "RQ3", model, u, "fold-ar, strong, no recovery",
                                  "relapse_pts", pairs, f_r, HEADLINE_SEEDS, "one-sided t > 0",
                                  kinds=kinds))  # fmt: skip
        for axis in ("p", "g"):
            if axis == "p":
                pts = pm[(pm["variant"] == "fold-ar")]
                setting = "fold-ar sweep over p, no recovery, methods pooled"
            else:
                pts = hr[(hr["model"] == model) & (hr["design"] == "G1") & (hr["variant"] == "fold-ar")]
                setting = "fold-ar G1 designs over g at strong, methods pooled"
            rows.append(_trend(ctx, "H3.2", model, setting, pts[axis], pts["relapse"], pts["seed"],
                               axis))  # fmt: skip
        mm = mech[(mech["model"] == model) & (mech["flip_type"] == HEADLINE[0]) &
                  (mech["rate"] == HEADLINE[1])]  # fmt: skip
        rows.append(_trend(ctx, "H3.3", model, "removed-update share vs relapse, fold-ar, all p",
                           mm["removed_update_share"], mm["relapse"], mm["seed"], "share"))  # fmt: skip
        for q in ("int8", "int4"):
            sel = pm[pm["variant"] == q]
            wide = sel.pivot_table(index="seed", columns="method", values="relapse", aggfunc="last")
            full = wide.reindex(columns=list(METHODS)).dropna()
            for s in sorted(set(wide.index) - set(full.index)):
                ctx.log(f"H3.4 {model} {q}: dropped seed {s} (not all four methods)")
            pairs = full.mean(axis=1).rename("r").reset_index()
            rows.append(component(
                ctx, "H3.4", "exploratory", model, None, f"{q}, mean relapse over the 4 methods",
                "relapse_pts", pairs, lambda v: v["r"], HEADLINE_SEEDS, "interval only",
                margin=m["blp"], margin_rule=m["blp_rule"], note=q,
            ))  # fmt: skip
    return rows


def _relapse_pairs(ctx: Ctx, sel: pd.DataFrame, what: str) -> pd.DataFrame:
    cols = {"f_u": "u", "f_r": "r", "f_cu": "cu", "f_cr": "cr"}
    out = sel[["model", "flip_type", "rate", "seed", *cols]].rename(columns=cols)
    for c in cols.values():
        out[f"{c}_dir"] = sel[f"dir_{c}"].to_numpy()
    bad = out[list(cols.values())].isna().any(axis=1)
    for _, r in out[bad].iterrows():
        ctx.log(f"{what}: dropped incomplete pair {r['model']}/{r['flip_type']}/{r['rate']}/{r['seed']}")
    return out[~bad].drop_duplicates(KEY, keep="last").reset_index(drop=True)


def _trend(ctx: Ctx, hyp: str, model: str, setting: str, x, y, seed, axis: str) -> dict:
    x, y, seed = (np.asarray(v, dtype=float) for v in (x, y, seed))
    rho, lo, hi, k = S.spearman_ci(x, y, seed, n=ctx.n_hier)
    row = component(ctx, hyp, "trend", model, None, setting, f"spearman(relapse, {axis})",
                    pd.DataFrame(), lambda v: [], HEADLINE_SEEDS, "seed-level bootstrap interval")  # fmt: skip
    row.update(estimate=rho, ci_low=lo, ci_high=hi, n_pairs=k, note=f"{int(np.isfinite(x * y).sum())} points")
    return row


def _decide(row: dict) -> str:
    if row["n_pairs"] < row["n_planned"] or (row["n_pairs"] == 0):
        return "inconclusive"
    hyp, lo, hi = row["hypothesis"], row["ci_low"], row["ci_high"]
    if hyp in ("H3.2", "H3.3"):
        if not np.isfinite(lo):
            return "inconclusive"
        return "supported" if row["estimate"] > 0 and lo > 0 else "not supported"
    if hyp in ("H1.4", "H3.4"):
        if not (np.isfinite(lo) and np.isfinite(hi)):
            return "inconclusive"
        m = row["margin"]
        if hyp == "H3.4" and row["note"] == "int4":
            return "supported" if lo > 0 else ("not supported" if hi <= 0 else "inconclusive")
        if -m < lo and hi < m:
            return "supported"
        return "not supported" if (lo >= m or hi <= -m) else "inconclusive"
    p = row["p_holm"] if row["level"] == "component" else row["p_value"]
    if not np.isfinite(p):
        return "inconclusive"
    ok = p < S.ALPHA
    if hyp == "H1.1":
        t = float(row["extra"].split("=")[1])
        ok = ok and np.isfinite(t) and t <= TIME_LIMIT
    return "supported" if ok else "not supported"


def _combine(decisions: list[str], rule: str) -> str:
    sup = decisions.count("supported")
    nos = decisions.count("not supported")
    if not decisions:
        return "inconclusive"
    if rule == "all":
        return "supported" if sup == len(decisions) else ("not supported" if nos else "inconclusive")
    if rule == "any":
        return "supported" if sup else ("not supported" if nos == len(decisions) else "inconclusive")
    k = int(rule.split(">=")[1])
    return "supported" if sup >= k else ("not supported" if len(decisions) - nos < k else "inconclusive")


RULES = {
    "H1.1": ("any per model, then all models", "any", "all"),
    "H1.2": ("all components", None, "all"),
    "H1.3": ("all components", None, "all"),
    "H1.4": ("all components (interval within ±BLP margin)", None, "all"),
    "H2": ("all primary components (fold-ar, strong, with recovery)", None, "all"),
    "H3.1": ("at least 2 of 4 methods per model, then all models", ">=2", "all"),
    "H3.2": ("all components (p and g, per model)", None, "all"),
    "H3.3": ("all components (per model)", None, "all"),
    "H3.4": ("all components (int8 within ±BLP margin, int4 above 0)", None, "all"),
}


def hypothesis_rows(comps: list[dict]) -> list[dict]:
    out = []
    for hyp in HYPOTHESES:
        rows = [r for r in comps if r["hypothesis"] == hyp and r["level"] == "component"]
        text, per_model, overall = RULES[hyp]
        if per_model is None:
            decision = _combine([r["decision"] for r in rows], overall)
        else:
            per = [_combine([r["decision"] for r in rows if r["model"] == m], per_model)
                   for m in MODELS]  # fmt: skip
            decision = _combine(per, overall)
        key = "p_holm" if rows and np.isfinite([r["p_holm"] for r in rows]).any() else "p_value"
        ranked = sorted(rows, key=lambda r: (np.nan_to_num(r[key], nan=2.0), r["model"] or ""))
        pick = (ranked[0] if per_model in ("any", ">=2") else ranked[-1]) if ranked else None
        row = {c: math.nan for c in HYP_COLUMNS}
        if pick is not None:
            row.update({c: pick[c] for c in HYP_COLUMNS})
        row.update(hypothesis=hyp, level="hypothesis", setting=f"rule: {text}", decision=decision,
                   note=(f"numbers of component {pick['model']} {pick['method'] or ''} "
                         f"{pick['setting']}" if pick else "no component"))  # fmt: skip
        if pick is None:
            row.update(family="", model="", method="")
        out.append(row)
    return out


def hypotheses(ctx: Ctx, rel: pd.DataFrame, mech: pd.DataFrame) -> pd.DataFrame:
    mg = {m: margins(ctx, m) for m in MODELS}
    comps = hyp_rq1(ctx, mg) + hyp_rq2(ctx, mg) + hyp_rq3(ctx, mg, rel, mech)
    for fam in ("RQ1", "RQ2", "RQ3"):
        idx = [i for i, r in enumerate(comps) if r["family"] == fam and r["level"] == "component"]
        adj = S.holm([comps[i]["p_value"] for i in idx], family_size=len(idx))
        for i, a in zip(idx, adj, strict=True):
            comps[i]["p_holm"] = a
    for r in comps:
        r["decision"] = _decide(r)
    df = pd.DataFrame(hypothesis_rows(comps) + comps, columns=HYP_COLUMNS)
    return df


# ---------------------------------------------------------------------------
# Relapse and mechanism
# ---------------------------------------------------------------------------


def relapse_table(ctx: Ctx) -> pd.DataFrame:
    """Relapse of every compressed unlearned model with its compressed retraining twin."""
    df = ctx.df
    k = df[own_eval(df) & (df["kind"] == "K")]
    cu = k[k["source_role"] == "unlearned"]
    if cu.empty:
        return pd.DataFrame(columns=RELAPSE_COLUMNS)
    by_id = k.set_index("id")
    t = df[own_eval(df) & (df["kind"] == "T")]
    a = df[own_eval(df) & (df["kind"] == "A")].set_index("id")
    rows = []
    for _, row in cu.iterrows():
        flip = f"{row['flip_type']}_r{int(row['rate']):02d}_s{int(row['seed'])}"
        retrain = f"T-{row['model']}-retain_r{int(row['rate']):02d}_s{int(row['seed'])}-e100"
        orig = f"T-{row['model']}-{flip}-e100"
        suffix = row["id"][len("K-" + row["source"]):]
        cr_id, co_id = f"K-{retrain}{suffix}", f"K-{orig}{suffix}"

        def get(frame, ident, col="forget_blp_pts", eval_name=flip):
            if ident not in frame.index:
                return math.nan, None
            hit = frame.loc[[ident]]
            hit = hit[hit["eval"] == eval_name] if "eval" in hit else hit
            if hit.empty:
                return math.nan, None
            return float(hit.iloc[-1][col]), hit.iloc[-1]["eval_dir"]

        f_cr, d_cr = get(by_id, cr_id)
        f_co, _ = get(by_id, co_id)
        f_u, d_u = get(a, row["source"])
        tt = t[t["eval"] == flip].set_index("id")
        f_r, d_r = get(tt, retrain)
        f_o, d_o = get(tt, orig)
        rows.append({**{c: row[c] for c in ("model", "flip_type", "rate", "seed", "method",
                                            "variant", "compression", "repair", "p",
                                            "ratio_label", "design", "g", "region", "recovery",
                                            "recovery_view")},
                     "f_o": f_o, "f_r": f_r, "f_u": f_u, "f_cu": row["forget_blp_pts"],
                     "f_cr": f_cr, "f_co": f_co, "id_cu": row["id"], "id_cr": cr_id,
                     "dir_o": d_o, "dir_r": d_r, "dir_u": d_u, "dir_cu": row["eval_dir"],
                     "dir_cr": d_cr})  # fmt: skip
    out = pd.DataFrame(rows)
    r = S.relapse(out["f_o"], out["f_r"], out["f_u"], out["f_cu"], out["f_cr"])
    for col, values in r.items():
        out[col] = values
    out = out.sort_values(["model", "flip_type", "rate", "variant", "method", "p", "design", "g",
                           "region", "seed"], kind="stable", na_position="first")  # fmt: skip
    return out[RELAPSE_COLUMNS].reset_index(drop=True)


def load_projection(root: Path | None, log: Callable[[str], None] = print) -> pd.DataFrame:
    """Every finished projection report (``checkpoints/D/projection/<unit>.csv``)."""
    if root is None:
        return pd.DataFrame()
    folder = Path(root) / "checkpoints" / "D" / "projection"
    frames = []
    for csv in sorted(folder.glob("*.csv")):
        if not csv.with_name(f"{csv.stem}.DONE").is_file():
            log(f"skip projection {csv.name}: no DONE")
            continue
        frames.append(pd.read_csv(csv))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def mechanism_table(proj: pd.DataFrame, rel: pd.DataFrame) -> pd.DataFrame:
    """H3.3: removed-update share per (unit, method, p), joined with fold-ar relapse.

    Share = 1 - sum ||PΔ||² / sum ||Δ||² over all producers (the update-weighted mean of
    the per-producer shares). ``mean_ari``: mean over groups.
    """
    if proj.empty:
        return pd.DataFrame(columns=MECH_COLUMNS)
    p = proj[np.isfinite(proj["removed_share"]) & (proj["delta_norm2"] > 0)].copy()
    p["removed"] = p["removed_share"] * p["delta_norm2"]
    g = p.groupby(["unit", "method", "p"], sort=True)
    agg = g.agg(removed=("removed", "sum"), total=("delta_norm2", "sum"),
                producers=("producer", "size")).reset_index()  # fmt: skip
    ari = (proj.drop_duplicates(["unit", "method", "p", "gid"])
           .groupby(["unit", "method", "p"], sort=True)["ari"].mean().rename("mean_ari"))
    agg = agg.merge(ari.reset_index(), on=["unit", "method", "p"], how="left")
    agg["removed_update_share"] = agg["removed"] / agg["total"]
    parsed = agg["unit"].str.extract(r"^(?P<model>[^-]+)-(?P<flip_type>[a-z]+)_r(?P<rate>\d{2})_s(?P<seed>\d+)$")
    agg = pd.concat([parsed, agg], axis=1)
    agg["rate"] = agg["rate"].astype("Int64")
    agg["seed"] = agg["seed"].astype("Int64")
    r = rel[(rel["variant"] == "fold-ar") & rel["design"].isna() & (rel["region"] == "all") &
            ~rel["recovery"].fillna(False).astype(bool)]  # fmt: skip
    r = r.drop_duplicates(["model", "flip_type", "rate", "seed", "method", "p"], keep="last")
    agg["p"] = agg["p"].astype(float).round(6)
    r = r.assign(p=r["p"].astype(float).round(6))
    out = agg.merge(r[["model", "flip_type", "rate", "seed", "method", "p", "relapse", "g_u", "g_uc"]],
                    on=["model", "flip_type", "rate", "seed", "method", "p"], how="left")  # fmt: skip
    return out[MECH_COLUMNS].sort_values(["model", "seed", "method", "p"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Headline table
# ---------------------------------------------------------------------------


def _row_sets(d: pd.DataFrame, own: bool = True) -> list[tuple[str, pd.DataFrame, str]]:
    """(label, rows, efficiency architecture rule) of the spec Section 11 table."""
    out = [("Original model", _original(d, own), "unmerged"),
           ("Retraining", _retrain(d, own), "unmerged")]  # fmt: skip
    out += [(METHOD_LABEL[u], _unl(d, u, own), "unmerged") for u in METHODS]
    for name, variant in (("Fold-AR", "fold-ar"), ("NM-SiLU", "nm_silu-calib"),
                          ("BN-pruning", "bn_prune-calib")):  # fmt: skip
        for label in ("mild", "strong"):
            out.append((f"{name} {label}", compressed(d, source_role="original", variant=variant,
                                                      label=label, own=own), f"fold-ar {label}"))  # fmt: skip
    for q in ("int8", "int4"):
        out.append((q.upper(), compressed(d, source_role="original", variant=q, own=own), q))
    return out


def _efficiency_row(ctx: Ctx, model: str, rule: str) -> tuple[dict, str]:
    """Block L numbers of the architecture of a headline row (one architecture, n = 1)."""
    lrows = ctx.df[(ctx.df["block"] == "L") & (ctx.df["model"] == model) &
                   (ctx.df["flip_type"] == HEADLINE[0]) & (ctx.df["rate"] == HEADLINE[1])]  # fmt: skip
    if rule == "unmerged":
        hit = lrows[lrows["kind"] == "T"]
    elif rule in ("int8", "int4"):
        hit = lrows[lrows["variant"] == rule]
    else:
        label = rule.split()[1]
        hit = lrows[(lrows["variant"] == "fold-ar") & lrows["design"].isna() &
                    (lrows["region"] == "all") &
                    has_label(lrows["ratio_label"], label)]  # fmt: skip
    if hit.empty:
        return {}, ""
    row = hit.iloc[-1]
    return {k: row[k] for k in EFFICIENCY}, row["id"]


def headline(ctx: Ctx, model: str) -> pd.DataFrame:
    d = ctx.flip()
    d = d[d["model"] == model]
    # Every row of these models, evaluated or not: time ratios exist before any evaluation.
    a = ctx.df
    a = a[(a["model"] == model) & (a["rate"] == HEADLINE[1]) &
          (a["flip_type"].isna() | (a["flip_type"] == HEADLINE[0]))]  # fmt: skip
    rows = []
    for (label, part, rule), (_, every, _) in zip(_row_sets(d), _row_sets(a, own=False),
                                                   strict=True):  # fmt: skip
        part = part.drop_duplicates(KEY, keep="last")
        every = every.drop_duplicates("id", keep="last")
        row = {"model": model, "method": label, "n_seeds": int(part["seed"].nunique())}
        eff, arch = _efficiency_row(ctx, model, rule)
        for metric in HEADLINE_METRICS:
            if metric in EFFICIENCY:
                value = eff.get(metric, math.nan)
                mean, lo, hi, n = (float(value), math.nan, math.nan, int(pd.notna(value)))
            elif metric == "time_ratio":
                mean, lo, hi, n = S.t_interval(every[metric])
            else:
                mean, lo, hi, n = S.t_interval(part[metric])
            row.update({f"{metric}_mean": mean, f"{metric}_low": lo, f"{metric}_high": hi,
                        f"{metric}_n": n})  # fmt: skip
        row["efficiency_arch"] = arch
        rows.append(row)
    cols = ["model", "method", "n_seeds"]
    for metric in HEADLINE_METRICS:
        cols += [f"{metric}_mean", f"{metric}_low", f"{metric}_high", f"{metric}_n"]
    return pd.DataFrame(rows, columns=cols + ["efficiency_arch"])


def single_model_ci(ctx: Ctx) -> pd.DataFrame:
    """Image-level bootstrap interval (1,000 resamples) of test mAP50-95 per headline model."""
    cols = ["id", "eval", "test_map_pts", "ci_low", "ci_high", "n_boot"]
    if not ctx.boot_map or ctx.root is None:
        return pd.DataFrame(columns=cols)
    d = ctx.flip()
    parts = [_original(d), _retrain(d)] + [_unl(d, u) for u in METHODS]
    rows = []
    for part in parts:
        for _, r in part.dropna(subset=["test_map_pts"]).iterrows():
            key = f"{r['model']}|{r['flip_type']}_r{int(r['rate']):02d}_s{int(r['seed'])}"
            try:
                lo, hi = S.percentile_ci(ctx.reps(r["eval_dir"], "map", key))
            except (OSError, KeyError, ValueError) as err:
                ctx.log(f"single-model bootstrap skipped for {r['id']}: {err}")
                continue
            rows.append({"id": r["id"], "eval": r["eval"], "test_map_pts": r["test_map_pts"],
                         "ci_low": lo, "ci_high": hi, "n_boot": ctx.n_pool})  # fmt: skip
    return pd.DataFrame(rows, columns=cols)


# ---------------------------------------------------------------------------
# Curves (long format)
# ---------------------------------------------------------------------------


def summarize(df: pd.DataFrame, by: list[str], metrics: list[str]) -> pd.DataFrame:
    """Mean, 95% t-interval and n of each metric per group, in long format."""
    rows = []
    if not df.empty:
        for keys, g in df.groupby(by, dropna=False, sort=True):
            keys = keys if isinstance(keys, tuple) else (keys,)
            for metric in metrics:
                if metric not in g or g[metric].notna().sum() == 0:
                    continue
                mean, lo, hi, n = S.t_interval(g[metric])
                rows.append({**dict(zip(by, keys, strict=True)), "metric": metric, "mean": mean,
                             "ci_low": lo, "ci_high": hi, "n": n})  # fmt: skip
    return pd.DataFrame(rows, columns=by + CURVE_STATS)


def _with_delta(ctx: Ctx, rows: pd.DataFrame, ref: pd.DataFrame, metrics: list[str],
                prefix: str = "d_") -> pd.DataFrame:  # fmt: skip
    """Add ``d_<metric>``: the row minus its reference of the same model, flip, rate, seed."""
    rows = rows.copy()
    ref = ref.drop_duplicates(KEY, keep="last").set_index(KEY)
    idx = pd.MultiIndex.from_frame(rows[KEY])
    for m in metrics:
        base = ref[m].reindex(idx).to_numpy(dtype=float) if len(ref) else np.full(len(rows), np.nan)
        rows[f"{prefix}{m}"] = rows[m].to_numpy(dtype=float) - base
    return rows


def curves(ctx: Ctx, rel: pd.DataFrame) -> dict[str, pd.DataFrame]:
    df = ctx.df
    base = ["test_map_pts", "forget_blp_pts", "test_tcr_pair_pts", "mem_auc", "agree_f1_raw",
            "agree_f1_cref"]  # fmt: skip
    k = df[own_eval(df) & (df["kind"] == "K") & (df["source_role"] == "original")]
    orig = df[own_eval(df) & (df["kind"] == "T") & (df["role"] == "original")]
    k = _with_delta(ctx, k, orig, ["test_map_pts", "forget_blp_pts"])
    metrics = base + ["d_test_map_pts", "d_forget_blp_pts"]
    out = {}
    plain = k[k["design"].isna() & (k["region"] == "all")]
    out["curves_compression"] = summarize(plain, CURVES["curves_compression"], metrics)
    out["curves_design"] = summarize(k[k["design"].notna()], CURVES["curves_design"], metrics)
    reg = k[k["design"].isna() & ~k["recovery"].fillna(False).astype(bool) &
            ((k["region"] != "all") | has_label(k["ratio_label"], "strong"))]  # fmt: skip
    reg = reg[reg["variant"] == "fold-ar"].assign(series="original")
    rr = rel[rel["design"].isna() & ~rel["recovery"].fillna(False).astype(bool) &
             (rel["variant"] == "fold-ar") &
             ((rel["region"] != "all") | has_label(rel["ratio_label"], "strong"))]  # fmt: skip
    rr = rr.assign(series=rr["method"])
    out["curves_region"] = pd.concat([
        summarize(reg, CURVES["curves_region"], metrics),
        summarize(rr, CURVES["curves_region"], ["relapse", "g_u", "g_uc"]),
    ], ignore_index=True)  # fmt: skip
    rel_metrics = ["relapse", "g_u", "g_uc", "residue_before", "residue_after"]
    rp = rel[rel["design"].isna() & (rel["region"] == "all") & ~rel["recovery"].fillna(False).astype(bool)]
    out["curves_relapse_p"] = summarize(rp, CURVES["curves_relapse_p"], rel_metrics)
    out["curves_relapse_g"] = summarize(rel[rel["design"].notna()], CURVES["curves_relapse_g"],
                                        rel_metrics)  # fmt: skip
    a = df[own_eval(df) & (df["kind"] == "A")]
    ret = df[own_eval(df) & (df["kind"] == "T") & (df["role"] == "retrain")]
    a = _with_delta(ctx, a, ret, ["test_map_pts", "forget_blp_pts"])
    out["curves_forget_time"] = summarize(
        a, CURVES["curves_forget_time"],
        ["time_ratio", "energy_ratio", "forget_blp_pts", "d_forget_blp_pts", "test_map_pts",
         "d_test_map_pts"])  # fmt: skip
    c = df[own_eval(df) & df["kind"].isin(["K", "U"]) & df["ratio_label"].notna() &
           df["design"].isna() & (df["region"] == "all") &
           (df["recovery_view"].isna() | (df["recovery_view"] == "retain")) &
           df["variant"].isin(["fold-ar", "nm_silu-calib"])]  # fmt: skip
    c = c.copy()
    rm = c[c["pipeline"] == "RM"]
    parts = []
    for (variant, label, rec), g in c.groupby(["variant", "ratio_label", "recovery"], dropna=False):
        ref = rm[(rm["variant"] == variant) & (rm["ratio_label"] == label) & (rm["recovery"] == rec)]
        parts.append(_with_delta(ctx, g, ref, ["test_map_pts", "forget_blp_pts"], "to_rm_"))
    c = pd.concat(parts, ignore_index=True) if parts else c
    out["curves_order"] = summarize(
        c, CURVES["curves_order"],
        ["test_map_pts", "forget_blp_pts", "agree_f1_cref", "agree_f1_raw", "to_rm_test_map_pts",
         "to_rm_forget_blp_pts", "time_ratio"])  # fmt: skip
    return out


# ---------------------------------------------------------------------------
# Everything
# ---------------------------------------------------------------------------


def build_all(ctx: Ctx) -> dict[str, pd.DataFrame]:
    """Every output table, by file stem."""
    rel = relapse_table(ctx)
    mech = mechanism_table(load_projection(ctx.root, ctx.log), rel)
    out = {f"headline_{m}": headline(ctx, m) for m in MODELS}
    out["hypotheses"] = hypotheses(ctx, rel, mech)
    out["relapse"] = rel.drop(columns=[c for c in rel.columns if c.startswith("dir_")])
    out["mechanism"] = mech
    out.update(curves(ctx, rel))
    out["single_model_ci"] = single_model_ci(ctx)
    return out


def write_all(tables: dict[str, pd.DataFrame], out_dir: Path) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for stem, table in tables.items():
        if has_absolute_path(table):
            raise ValueError(f"{stem}: a cell holds an absolute path. Nothing written for it.")
        path = out_dir / f"{stem}.csv"
        table.to_csv(path, index=False, float_format="%.6g")
        written.append(path)
    return written
