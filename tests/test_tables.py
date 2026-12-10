"""Result tables (nmu.analysis.tables and the two scripts), on the fake results tree."""

from __future__ import annotations

import math
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

import analysis_tree as tree
from nmu import paths
from nmu.analysis import collect as c
from nmu.analysis import tables as T

SPEC_11 = ["Test mAP50-95", "Test mAP50", "BLP (forget)", "TCR (test)", "Memorization AUC",
           "Agreement", "Params", "FLOPs", "Size", "Latency GPU", "Latency CPU", "Time ratio"]  # fmt: skip
ROWS = ["Original model", "Retraining", "FT", "NegGrad+", "SCRUB", "SSD", "Fold-AR mild",
        "Fold-AR strong", "NM-SiLU mild", "NM-SiLU strong", "BN-pruning mild",
        "BN-pruning strong", "INT8", "INT4"]  # fmt: skip
DECISIONS = {"supported", "not supported", "inconclusive"}


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    root = tmp_path_factory.mktemp("analysis") / "data"
    expect = tree.build(root)
    df = c.collect(root, ratios=tree.RATIOS, log=lambda m: None)
    log: list[str] = []
    ctx = T.Ctx(df, root=root, log=log.append, n_hier=2000, n_pool=300)
    tables = T.build_all(ctx)
    return root, expect, ctx, tables, log


def _blp(expect, key) -> float:
    return 100 * expect[key]["forget_blp"]


def test_headline(built):
    _, expect, _, tables, _ = built
    for model in T.MODELS:
        h = tables[f"headline_{model}"]
        assert list(h["method"]) == ROWS
        assert [T.HEADLINE_METRICS[m] for m in T.HEADLINE_METRICS] == SPEC_11
        for metric in T.HEADLINE_METRICS:
            for part in ("mean", "low", "high", "n"):
                assert f"{metric}_{part}" in h.columns
    h = tables["headline_yolov8n"].set_index("method")
    orig = [_blp(expect, ("original", s)) for s in tree.SEEDS]
    assert h.loc["Original model", "forget_blp_pts_mean"] == pytest.approx(np.mean(orig))
    assert h.loc["Original model", "forget_blp_pts_n"] == 5
    lo, hi = h.loc["Original model", ["forget_blp_pts_low", "forget_blp_pts_high"]]
    assert lo < np.mean(orig) < hi
    assert h.loc["FT", "time_ratio_mean"] == pytest.approx(0.1)
    assert h.loc["SSD", "params_mean"] == 3.0e6 and h.loc["SSD", "params_n"] == 1
    assert h.loc["Fold-AR strong", "n_seeds"] == 5  # p = 0.5 is strong
    assert h.loc["NM-SiLU strong", "n_seeds"] == 0  # not in the fake tree: missing
    assert h.loc["Retraining", "time_ratio_mean"] == pytest.approx(1.0)
    # yolo11n has no runs: every cell is missing, never filled.
    y = tables["headline_yolo11n"]
    assert (y["n_seeds"] == 0).all() and y["test_map_pts_mean"].isna().all()


def test_hypotheses(built):
    _, _, _, tables, _ = built
    hyp = tables["hypotheses"]
    assert list(hyp.columns) == T.HYP_COLUMNS
    top = hyp[hyp["level"] == "hypothesis"]
    assert list(top["hypothesis"]) == list(T.HYPOTHESES)
    assert set(top["decision"]) <= DECISIONS and top["decision"].ne("").all()
    assert set(hyp["decision"]) <= DECISIONS
    # yolo11n has no runs, so every hypothesis that needs both models is inconclusive.
    assert (top["decision"] == "inconclusive").all()
    comp = hyp[hyp["level"] == "component"].set_index(["hypothesis", "model", "method"], drop=False)
    # H1.2: every method keeps far more bad-label preference than retraining.
    for u in T.METHODS:
        row = comp.loc[("H1.2", "yolov8n", u)]
        assert row["n_pairs"] == 5 and row["decision"] == "supported", row.to_dict()
        assert row["p_holm"] >= row["p_value"]
        assert np.isfinite(row["hb_low"]) and row["hb_low"] < row["estimate"] < row["hb_high"]
        assert comp.loc[("H1.2", "yolo11n", u), "decision"] == "inconclusive"
        assert comp.loc[("H1.2", "yolo11n", u), "n_pairs"] == 0
    # H1.1: the test-mAP difference is -0.5 points at every seed (inside ±1), SSD takes 2%
    # of the retraining time, the others 10%.
    ssd = comp.loc[("H1.1", "yolov8n", "ssd")]
    assert ssd["estimate"] == pytest.approx(-0.5) and ssd["margin"] == 1.0
    assert ssd["decision"] == "supported" and ssd["extra"].startswith("time_ratio=0.02")
    # H1.3 at p = 0.2: 3 seeds of Fold-AR 3 points above BN-scale pruning.
    h13 = hyp[(hyp["hypothesis"] == "H1.3") & hyp["setting"].str.startswith("p=0.2")]
    h13 = h13[h13["model"] == "yolov8n"].iloc[0]
    assert h13["n_pairs"] == 3 and h13["n_planned"] == 3
    assert h13["estimate"] == pytest.approx(3.1, abs=1e-6)
    # Holm inside RQ1 counts every planned component (26), with or without data.
    rq1 = hyp[(hyp["family"] == "RQ1") & (hyp["level"] == "component")]
    assert len(rq1) == 26
    p = rq1["p_value"].to_numpy(dtype=float)
    assert np.allclose(rq1["p_holm"], T.S.holm(p, family_size=26), equal_nan=True)
    # Secondary H2 rows are not in a Holm family.
    assert hyp.loc[hyp["level"] == "secondary", "p_holm"].isna().all()


def test_relapse_and_mechanism(built):
    _, expect, _, tables, _ = built
    rel = tables["relapse"]
    assert list(rel.columns) == [c for c in T.RELAPSE_COLUMNS if not c.startswith("dir_")]
    assert len(rel) == 4 * 5  # 4 methods x 5 seeds at p = 0.5
    row = rel[(rel["method"] == "scrub") & (rel["seed"] == 3)].iloc[0]
    f_u, f_r = _blp(expect, ("scrub", 3)), _blp(expect, ("retrain", 3))
    f_cu = _blp(expect, ("K", "K-A-yolov8n-confusion_r10_s3-scrub-sel-fold-ar-p50"))
    f_cr = _blp(expect, ("K", "K-T-yolov8n-retain_r10_s3-e100-fold-ar-p50"))
    assert row["relapse"] == pytest.approx((f_cu - f_cr) - (f_u - f_r))
    assert row["g_u"] == pytest.approx(f_u - f_r) and row["g_uc"] == pytest.approx(f_cu - f_cr)
    assert row["residue_before"] == pytest.approx((f_u - f_r) / (_blp(expect, ("original", 3)) - f_r))
    assert row["ratio_label"] == "strong" and row["variant"] == "fold-ar"
    mech = tables["mechanism"]
    assert list(mech.columns) == T.MECH_COLUMNS
    assert len(mech) == 4
    m = mech[mech["method"] == "ft"].iloc[0]
    assert m["removed_update_share"] == pytest.approx(expect["removed_share"])
    assert m["mean_ari"] == pytest.approx(expect["mean_ari"])
    ft0 = rel[(rel["method"] == "ft") & (rel["seed"] == 0)].iloc[0]
    assert m["relapse"] == pytest.approx(ft0["relapse"])


def test_curves(built):
    _, _, _, tables, _ = built
    for name, by in T.CURVES.items():
        assert list(tables[name].columns) == by + T.CURVE_STATS, name
    comp = tables["curves_compression"]
    bn = comp[(comp["variant"] == "bn_prune-calib") & (comp["metric"] == "test_map_pts")].iloc[0]
    assert (bn["mean"], bn["n"], bn["p"]) == (pytest.approx(52.0), 3, pytest.approx(0.2))
    rp = tables["curves_relapse_p"]
    assert set(rp["method"]) == set(T.METHODS) and (rp["n"] == 5).all()
    ft = tables["curves_forget_time"]
    tr = ft[(ft["method"] == "ft") & (ft["metric"] == "time_ratio")].iloc[0]
    assert tr["mean"] == pytest.approx(0.1)


def test_pairs_by_seed_not_position(built):
    _, _, ctx, _, _ = built
    log: list[str] = []
    d = ctx.flip()
    u = T._unl(d, "ft")
    r = T._retrain(d)
    u = u[u["seed"] != 1]  # FT lacks seed 1, retraining lacks seed 3
    r = r[r["seed"] != 3]
    pairs = T.join(T.Ctx(ctx.df, log=log.append), {"u": u, "r": r}, "forget_blp_pts", "test")
    assert sorted(pairs["seed"]) == [0, 2, 4]
    for _, row in pairs.iterrows():
        s = row["seed"]
        assert row["u"] == u[u["seed"] == s]["forget_blp_pts"].iloc[0]
        assert row["r"] == r[r["seed"] == s]["forget_blp_pts"].iloc[0]
    assert sum("dropped incomplete pair" in m for m in log) == 2
    assert any("/1 (missing u)" in m for m in log) and any("/3 (missing r)" in m for m in log)


def test_decisions():
    base = {"hypothesis": "H1.2", "level": "component", "n_pairs": 5, "n_planned": 5,
            "p_holm": 0.01, "p_value": 0.001, "ci_low": 1.0, "ci_high": 2.0, "estimate": 1.5,
            "margin": 2.0, "extra": "", "note": ""}  # fmt: skip
    assert T._decide(base) == "supported"
    assert T._decide({**base, "p_holm": 0.2}) == "not supported"
    assert T._decide({**base, "n_pairs": 4}) == "inconclusive"  # a missing seed
    h14 = {**base, "hypothesis": "H1.4"}
    assert T._decide({**h14, "ci_low": -1.0, "ci_high": 1.5}) == "supported"
    assert T._decide({**h14, "ci_low": 2.5, "ci_high": 4.0}) == "not supported"
    assert T._decide({**h14, "ci_low": 1.0, "ci_high": 3.0}) == "inconclusive"
    h11 = {**base, "hypothesis": "H1.1", "extra": "time_ratio=0.3"}
    assert T._decide(h11) == "not supported"  # equivalent but too slow
    assert T._combine(["supported", "inconclusive"], "any") == "supported"
    assert T._combine(["not supported", "not supported", "supported", "inconclusive"], ">=2") == "inconclusive"
    assert T._combine(["supported", "not supported"], "all") == "not supported"


def test_no_absolute_path(built, tmp_path):
    root, _, _, tables, _ = built
    written = T.write_all(tables, tmp_path / "out")
    assert {p.stem for p in written} >= {"headline_yolov8n", "hypotheses", "relapse",
                                         "mechanism", "curves_relapse_g"}  # fmt: skip
    for path in written:
        text = path.read_text()
        for bad in (str(root), str(paths.repo_root()), "/home/", "/run/", "/tmp/"):
            assert bad not in text, (path.name, bad)
    with pytest.raises(ValueError):
        T.write_all({"bad": pd.DataFrame({"x": [str(root)]})}, tmp_path / "out2")


def test_scripts_end_to_end(tmp_path):
    root = tmp_path / "data"
    tree.build(root)
    ratios = tmp_path / "ratios.yaml"
    ratios.write_text("yolov8n:\n  mild: 0.3\n  strong: 0.5\n")
    env = {**os.environ, "NM_DATA_ROOT": str(root), "NMU_RATIOS_FILE": str(ratios)}
    out = tmp_path / "results"
    repo = paths.repo_root()
    for script in ("collect_results.py", "make_tables.py"):
        args = [sys.executable, str(repo / "scripts" / script), "--out", str(out), "--quiet"]
        if script == "make_tables.py":
            args += ["--tidy", str(out / "tidy_runs.csv"), "--cache", str(tmp_path / "cache")]
        run = subprocess.run(args, cwd=repo, env=env, capture_output=True, text=True,
                             timeout=600, check=False)  # fmt: skip
        assert run.returncode == 0, run.stderr[-2000:]
    names = {p.name for p in out.glob("*.csv")}
    assert {"tidy_runs.csv", "missing.csv", "headline_yolov8n.csv", "headline_yolo11n.csv",
            "hypotheses.csv", "relapse.csv", "mechanism.csv"} <= names  # fmt: skip
    assert {f"{n}.csv" for n in T.CURVES} <= names
    for p in out.glob("*.csv"):
        assert str(root) not in p.read_text(), p.name
    tidy = pd.read_csv(out / "tidy_runs.csv")
    assert tidy["block"].fillna("").str.contains("D").any()  # blocks come from the job generators
    miss = pd.read_csv(out / "missing.csv")
    assert "T-yolov8n-confusion_r10_s0-e100" not in set(miss["job_id"])
    hyp = pd.read_csv(out / "hypotheses.csv")
    assert hyp["decision"].isin(DECISIONS).all()
    assert not math.isnan(hyp.loc[hyp["level"] == "component", "n_pairs"].sum())
