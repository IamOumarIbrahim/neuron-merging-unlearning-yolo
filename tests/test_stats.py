"""Statistics with known answers (nmu.analysis.stats)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from nmu.analysis import stats as S


def test_t_interval():
    mean, lo, hi, n = S.t_interval([1, 2, 3])
    half = 4.302652729911275 * 1 / math.sqrt(3)  # t(0.975, df=2) x sd 1 / sqrt(3)
    assert (mean, n) == (2.0, 3)
    assert lo == pytest.approx(2 - half) and hi == pytest.approx(2 + half)
    assert S.t_interval([1.0, np.nan, 3.0])[3] == 2  # NaN is dropped, never filled
    one = S.t_interval([5.0])
    assert one[0] == 5.0 and math.isnan(one[1]) and one[3] == 1
    assert math.isnan(S.t_interval([])[0])


def test_paired_t():
    # d = [1, 2, 3]: t = 2 / (1 / sqrt 3) = sqrt 12, df = 2. For df = 2 the upper tail is
    # 0.5 (1 - t / sqrt(t^2 + 2)) = 0.5 (1 - sqrt(12 / 14)).
    t, p = S.paired_t([1, 2, 3], 0.0, "greater")
    tail = 0.5 * (1 - math.sqrt(12 / 14))
    assert t == pytest.approx(math.sqrt(12))
    assert p == pytest.approx(tail)
    assert S.paired_t([1, 2, 3], 0.0, "two-sided")[1] == pytest.approx(2 * tail)
    assert S.paired_t([1, 2, 3], 0.0, "less")[1] == pytest.approx(1 - tail)
    assert math.isnan(S.paired_t([1.0], 0.0)[1])  # one pair: no test
    t, p = S.paired_t([3.0, 3.0, 3.0], 2.0, "greater")  # zero variance above the value
    assert t == math.inf and p == 0.0


def test_tost():
    # Textbook case: differences close to 0, small spread, margin 1: equivalent.
    d = [0.1, -0.2, 0.3, 0.0, 0.1]
    p = S.tost(d, 1.0)
    mean, sd, n = np.mean(d), np.std(d, ddof=1), len(d)
    t_low = (mean + 1.0) / (sd / math.sqrt(n))
    t_high = (mean - 1.0) / (sd / math.sqrt(n))
    from scipy import stats

    assert p == pytest.approx(max(stats.t.sf(t_low, n - 1), stats.t.cdf(t_high, n - 1)))
    assert p < 0.05
    # Equal to the 90% interval inside the margins.
    lo, hi = S.t_interval(d, conf=0.90)[1:3]
    assert -1.0 < lo and hi < 1.0
    # Clearly not equivalent.
    assert S.tost([2.0, 2.5, 1.8, 2.2, 2.1], 1.0) > 0.5
    # A mean exactly at the margin: the upper one-sided test has t = 0, p = 0.5.
    assert S.tost([0.5, 1.0, 1.5], 1.0) == pytest.approx(0.5)
    # Wide spread with 3 seeds: not equivalent even with a mean of 0.
    assert S.tost([-1.5, 0.0, 1.5], 1.0) > 0.05


def test_holm():
    adj = S.holm([0.01, 0.04, 0.03])
    assert adj == pytest.approx([0.03, 0.06, 0.06])
    # A planned test without a p-value counts as p = 1: the multiplier stays 4.
    adj = S.holm([0.01, np.nan, 0.04, 0.03], family_size=4)
    assert adj[0] == pytest.approx(0.04) and math.isnan(adj[1])
    assert adj[2] == pytest.approx(0.09) and adj[3] == pytest.approx(0.09)
    assert S.holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])
    with pytest.raises(ValueError):
        S.holm([0.1, 0.2], family_size=1)


def test_margin_rule():
    assert S.margin_rule(0.4, 1.0)[0] == 1.0
    margin, rule = S.margin_rule(1.3, 1.0)
    assert margin == pytest.approx(2.6) and rule.startswith("2 x SD")
    assert S.margin_rule(math.nan, 2.0) == (2.0, "fixed (SD unknown)")


def test_spearman_ci():
    seeds = np.repeat(np.arange(5), 5)
    p = np.tile([0.1, 0.2, 0.3, 0.5, 0.7], 5)
    rho, lo, hi, k = S.spearman_ci(p, 10 * p, seeds, n=2000)
    assert rho == pytest.approx(1.0) and k == 5
    assert lo > 0 and hi == pytest.approx(1.0)
    # No relation: the interval holds 0.
    up, down = [1, 5, 3, 2, 4], [3, 5, 1, 4, 2]  # rho +0.3 and -0.3 within a seed
    y = np.concatenate([up if s % 2 == 0 else down for s in range(5)]).astype(float)
    rho, lo, hi, _ = S.spearman_ci(p, y, seeds, n=2000)
    assert abs(rho) < 0.2 and lo < 0 < hi
    # One cluster only: no interval.
    assert math.isnan(S.spearman_ci([1, 2, 3], [1, 2, 3], [0, 0, 0], n=10)[1])


def test_relapse():
    out = S.relapse(f_o=[60.0, 12.0], f_r=[10.0, 10.0], f_u=[25.0, 11.0], f_cu=[30.0, 14.0],
                    f_cr=[12.0, 11.0])  # fmt: skip
    assert out["g_u"] == pytest.approx([15.0, 1.0])
    assert out["g_uc"] == pytest.approx([18.0, 3.0])
    assert out["relapse"] == pytest.approx([3.0, 2.0])
    # Residue: gap 50 points (kept), gap 2 points (< 5: left out).
    assert out["residue_before"][0] == pytest.approx(15 / 50)
    assert out["residue_after"][0] == pytest.approx(18 / 50)
    assert math.isnan(out["residue_before"][1]) and math.isnan(out["residue_after"][1])
    # A gap of exactly 5 points counts.
    assert S.relapse([15.0], [10.0], [12.0], [12.0], [10.0])["residue_before"][0] == pytest.approx(0.4)
    # A missing input stays missing.
    assert math.isnan(S.relapse([60.0], [10.0], [np.nan], [30.0], [12.0])["relapse"][0])


def test_hier_bootstrap():
    """With zero seed-to-seed variance, resampling the seeds adds nothing: the hierarchical
    interval equals the image-level interval of the seed mean."""
    rng = np.random.default_rng(0)
    num = rng.integers(0, 3, size=300).astype(float)
    den = np.full(300, 2.0)
    pools = []
    for s in range(5):  # five identical seeds, independent image resamples
        w = S.resample_weights(300, 1000, seed=100 + s)
        pools.append(100 * S.share_pool(num, den, w))
    hier = S.percentile_ci(S.hier_bootstrap(pools, n=10_000, seed=0))
    image = S.percentile_ci(S.hier_bootstrap(pools, n=10_000, seed=1, resample_seeds=False))
    width = image[1] - image[0]
    assert abs(hier[0] - image[0]) < 0.1 * width and abs(hier[1] - image[1]) < 0.1 * width
    # With seed-to-seed variance, the hierarchical interval is wider.
    shifted = [p + 3.0 * s for s, p in enumerate(pools)]
    wide = S.percentile_ci(S.hier_bootstrap(shifted, n=10_000))
    assert wide[1] - wide[0] > 1.5 * width
    assert len(S.hier_bootstrap([])) == 0


def test_share_pool_and_blp_counts(tmp_path):
    import analysis_tree as tree

    share = tree.boxes(tmp_path, 0.4, np.random.default_rng(2), seed=0)
    order, num, den = S.blp_counts(tmp_path / "boxes.npz")
    assert len(order) == tree.N_IMG
    assert num.sum() / den.sum() == pytest.approx(share)
    # Weights of the full sample give the logged value.
    assert S.share_pool(num, den, np.ones((1, len(order))))[0] == pytest.approx(share)
    with pytest.raises(ValueError):
        S.blp_counts(tmp_path / "boxes.npz", image_ids=order[:-1])


def test_map_pool(tmp_path):
    """``map_pool`` reuses ``bootstrap_map`` and follows the given image order."""
    from nmu.eval.run import bootstrap_map, write_stats

    rng = np.random.default_rng(3)
    ids = [f"i{k}" for k in range(6)]
    tp = [rng.random((4, 10)) < 0.5 for _ in ids]
    conf = [rng.random(4) for _ in ids]
    pred = [rng.integers(0, 3, 4).astype(float) for _ in ids]
    tgt = [rng.integers(0, 3, 3).astype(float) for _ in ids]
    write_stats(tmp_path / "s.npz", ids, tp, conf, pred, tgt)
    idx = rng.integers(0, 6, size=(4, 6))
    direct = bootstrap_map(tmp_path / "s.npz", image_idx=idx)
    assert S.map_pool(tmp_path / "s.npz", idx, ids) == pytest.approx(direct)
    rev = ids[::-1]  # the same images in another order
    assert S.map_pool(tmp_path / "s.npz", 5 - idx, rev) == pytest.approx(direct)
