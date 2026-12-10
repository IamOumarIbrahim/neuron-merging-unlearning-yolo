"""Statistics of spec Section 12 and relapse of spec Section 9.8.

All inputs are per-seed values or per-seed paired differences, already joined on
(model, flip type, rate, seed) by the caller. Every function returns NaN (never a made-up
number) when it has too little data.

====================  ==============================================================
``t_interval``        mean with a 95% t-interval (df = n - 1)
``paired_t``          one-sample t-test of paired differences against ``mu0``
``tost``              two one-sided tests for equivalence within ``±margin``
``holm``              Holm–Bonferroni adjusted p-values
``margin_rule``       the equivalence margin rule (twice the seed SD if that is larger)
``spearman_ci``       Spearman ρ with a seed-level (cluster) bootstrap interval
``hier_bootstrap``    seeds resampled, then image-level replicates within each seed
``share_pool``        image-level bootstrap replicates of a share such as BLP
``map_pool``          image-level bootstrap replicates of test mAP50-95 (``bootstrap_map``)
``relapse``           ``G_U``, ``G_UC``, ``R`` and the normalised residue
====================  ==============================================================
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from scipy import stats as st

ALPHA = 0.05
N_HIER = 10_000   # hierarchical bootstrap resamples (spec 12)
N_SINGLE = 1_000  # single-model image-level bootstrap resamples (spec 12)
BOOT_SEED = 0
MIN_GAP = 5.0     # normalised residue only where F(θ_o) - F(θ_r) >= 5 points


def _clean(x) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64).ravel()
    return a[np.isfinite(a)]


def t_interval(x, conf: float = 0.95) -> tuple[float, float, float, int]:
    """(mean, low, high, n) of the finite values. Fewer than 2 values: no interval."""
    a = _clean(x)
    n = len(a)
    if n == 0:
        return math.nan, math.nan, math.nan, 0
    mean = float(a.mean())
    if n < 2:
        return mean, math.nan, math.nan, n
    half = float(st.t.ppf(0.5 + conf / 2, n - 1) * a.std(ddof=1) / math.sqrt(n))
    return mean, mean - half, mean + half, n


def paired_t(d, mu0: float = 0.0, alternative: str = "two-sided") -> tuple[float, float]:
    """(t, p) of the test that the mean of ``d`` differs from ``mu0``.

    ``alternative``: ``greater`` (mean > mu0), ``less`` or ``two-sided``. With zero
    variance the statistic is ±inf (or NaN when the mean equals ``mu0``).
    """
    a = _clean(d)
    n = len(a)
    if n < 2:
        return math.nan, math.nan
    diff = float(a.mean()) - mu0
    se = float(a.std(ddof=1)) / math.sqrt(n)
    if se == 0.0:
        if diff == 0.0:
            return math.nan, 1.0
        t = math.copysign(math.inf, diff)
    else:
        t = diff / se
    df = n - 1
    if alternative == "greater":
        p = float(st.t.sf(t, df))
    elif alternative == "less":
        p = float(st.t.cdf(t, df))
    elif alternative == "two-sided":
        p = float(2 * st.t.sf(abs(t), df))
    else:
        raise ValueError(f"alternative must be greater, less or two-sided, not {alternative!r}.")
    return t, p


def tost(d, margin: float, low: float | None = None) -> float:
    """p-value of the two one-sided tests that the mean of ``d`` lies in (low, margin).

    ``low`` defaults to ``-margin``. Equivalence is claimed when p < α, which is the
    same as the (1 - 2α) t-interval lying inside the bounds.
    """
    low = -margin if low is None else low
    _, p_low = paired_t(d, low, "greater")
    _, p_high = paired_t(d, margin, "less")
    if math.isnan(p_low) or math.isnan(p_high):
        return math.nan
    return max(p_low, p_high)


def holm(pvalues, family_size: int | None = None) -> np.ndarray:
    """Holm–Bonferroni adjusted p-values (NaN stays NaN).

    ``family_size`` (default: the number of finite p-values) is the size of the planned
    family. A planned test without a p-value yet counts as p = 1, so an incomplete
    family is never corrected less than the full one.
    """
    p = np.asarray(pvalues, dtype=np.float64)
    finite = np.isfinite(p)
    m = int(family_size) if family_size is not None else int(finite.sum())
    if m < finite.sum():
        raise ValueError("family_size is smaller than the number of p-values.")
    out = np.full_like(p, np.nan)
    if not finite.any():
        return out
    idx = np.flatnonzero(finite)
    order = idx[np.argsort(p[idx], kind="stable")]
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        out[i] = running
    return out


def margin_rule(sd: float, base: float) -> tuple[float, str]:
    """Spec 12: if the retraining models' seed-to-seed SD is larger than the margin, the
    margin becomes twice the SD. Returns (margin, which rule applied)."""
    if sd is not None and np.isfinite(sd) and sd > base:
        return 2.0 * float(sd), f"2 x SD ({sd:.3f})"
    if sd is None or not np.isfinite(sd):
        return float(base), "fixed (SD unknown)"
    return float(base), f"fixed (SD {sd:.3f})"


def percentile_ci(values, conf: float = 0.95) -> tuple[float, float]:
    a = _clean(values)
    if len(a) == 0:
        return math.nan, math.nan
    lo, hi = np.percentile(a, [50 * (1 - conf), 50 * (1 + conf)])
    return float(lo), float(hi)


def spearman(x, y) -> float:
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 3 or np.all(x == x[0]) or np.all(y == y[0]):
        return math.nan
    rx, ry = st.rankdata(x), st.rankdata(y)
    return float(np.corrcoef(rx, ry)[0, 1])


def spearman_ci(x, y, cluster, n: int = N_HIER, seed: int = BOOT_SEED,
                conf: float = 0.95) -> tuple[float, float, float, int]:  # fmt: skip
    """(ρ, low, high, number of clusters): ρ over all points, interval from resampling
    the clusters (seeds) with replacement and taking all points of each drawn cluster."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    c = np.asarray(cluster)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y, c = x[ok], y[ok], c[ok]
    rho = spearman(x, y)
    keys = list(dict.fromkeys(c.tolist()))
    k = len(keys)
    if math.isnan(rho) or k < 2:
        return rho, math.nan, math.nan, k
    members = [np.flatnonzero(c == key) for key in keys]
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, k, size=(n, k))
    reps = np.empty(n)
    for b in range(n):
        idx = np.concatenate([members[j] for j in draws[b]])
        reps[b] = spearman(x[idx], y[idx])
    lo, hi = percentile_ci(reps, conf)
    return rho, lo, hi, k


def hier_bootstrap(pools: list[np.ndarray], n: int = N_HIER, seed: int = BOOT_SEED,
                   resample_seeds: bool = True) -> np.ndarray:  # fmt: skip
    """Hierarchical bootstrap of a mean over seeds (spec 12).

    ``pools[s]`` holds image-level bootstrap replicates of seed ``s``'s statistic (for
    example a paired difference, both models scored on the same resampled images).
    Each of the ``n`` replicates draws the seeds with replacement (or keeps them all when
    ``resample_seeds`` is False), takes one image-level replicate of each drawn seed at
    random, and averages them.
    """
    pools = [np.asarray(p, dtype=np.float64) for p in pools if len(p)]
    k = len(pools)
    if k == 0:
        return np.array([])
    rng = np.random.default_rng(seed)
    chosen = rng.integers(0, k, size=(n, k)) if resample_seeds else np.tile(np.arange(k), (n, 1))
    sizes = np.array([len(p) for p in pools])
    pick = (rng.random((n, k)) * sizes[chosen]).astype(np.int64)
    flat = np.concatenate(pools)
    start = np.r_[0, np.cumsum(sizes)[:-1]]
    return flat[start[chosen] + pick].mean(axis=1)


def resample_weights(n_items: int, n: int, seed) -> np.ndarray:
    """(n, n_items) counts of each item in ``n`` resamples with replacement."""
    rng = np.random.default_rng(seed)
    return rng.multinomial(n_items, np.full(n_items, 1.0 / n_items), size=n)


def share_pool(num: np.ndarray, den: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Replicates of ``sum(num) / sum(den)`` over images, one per row of ``weights``.

    ``num`` and ``den`` are per-image counts (for BLP: forget boxes where the bad class
    wins, and forget boxes with a matched prediction).
    """
    top = weights @ np.asarray(num, dtype=np.float64)
    bottom = weights @ np.asarray(den, dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(bottom > 0, top / bottom, np.nan)


def blp_counts(boxes_npz: Path, image_ids: list[str] | None = None):
    """Per forget image: (image IDs, boxes where the bad class wins, matched boxes).

    Same rule as ``nmu.eval.core.preference_share``: a box counts when it has a matched
    raw prediction, and it prefers the bad class when the bad-class score is higher than
    the true-class score. With ``image_ids`` the counts follow that order.
    """
    with np.load(boxes_npz) as f:
        scores, true, bad = f["forget_scores"], f["forget_cls_true"], f["forget_cls_bad"]
        img = f["forget_image_id"].astype(str)
    hit = ~np.isnan(scores).any(axis=1)
    rows = np.arange(len(true))
    pref = np.zeros(len(true), dtype=bool)
    pref[hit] = scores[rows[hit], bad[hit].astype(int)] > scores[rows[hit], true[hit].astype(int)]
    order = list(dict.fromkeys(img.tolist())) if image_ids is None else list(image_ids)
    pos = {k: i for i, k in enumerate(order)}
    if any(i not in pos for i in img):
        raise ValueError(f"{boxes_npz}: forget images differ from the given image IDs.")
    where = np.array([pos[i] for i in img], dtype=np.int64)
    num = np.bincount(where, weights=pref, minlength=len(order))
    den = np.bincount(where, weights=hit, minlength=len(order))
    return order, num, den


def map_pool(stats_npz: Path, index: np.ndarray, image_ids: list[str] | None = None) -> np.ndarray:
    """Test mAP50-95 (fraction) of each row of ``index`` (image positions in
    ``image_ids`` order), recomputed by ``nmu.eval.run.bootstrap_map``."""
    from nmu.eval.run import bootstrap_map

    index = np.atleast_2d(np.asarray(index, dtype=np.int64))
    if image_ids is not None:
        with np.load(stats_npz) as f:
            saved = f["image_ids"].astype(str).tolist()
        if saved != list(image_ids):
            pos = {k: i for i, k in enumerate(saved)}
            if set(pos) != set(image_ids):
                raise ValueError(f"{stats_npz}: test images differ from the given image IDs.")
            index = np.vectorize(lambda j: pos[image_ids[j]])(index)
    return bootstrap_map(stats_npz, image_idx=index)


def relapse(f_o, f_r, f_u, f_cu, f_cr, min_gap: float = MIN_GAP) -> dict[str, np.ndarray]:
    """Relapse of spec 9.8, every input in BLP points (arrays of equal length).

    ``g_u = F(U(θ_o)) - F(θ_r)``, ``g_uc = F(C(U(θ_o))) - F(C(θ_r))``, ``r = g_uc - g_u``.
    Normalised residue before and after compression: ``g_u / gap`` and ``g_uc / gap`` with
    ``gap = F(θ_o) - F(θ_r)``, only where ``gap >= min_gap`` (else NaN).
    """
    f_o, f_r, f_u, f_cu, f_cr = (np.asarray(v, dtype=np.float64) for v in (f_o, f_r, f_u, f_cu, f_cr))
    g_u = f_u - f_r
    g_uc = f_cu - f_cr
    gap = f_o - f_r
    ok = np.isfinite(gap) & (gap >= min_gap)
    with np.errstate(invalid="ignore", divide="ignore"):
        before = np.where(ok, g_u / np.where(ok, gap, 1.0), np.nan)
        after = np.where(ok, g_uc / np.where(ok, gap, 1.0), np.nan)
    return {"g_u": g_u, "g_uc": g_uc, "relapse": g_uc - g_u, "gap": gap,
            "residue_before": before, "residue_after": after}  # fmt: skip
