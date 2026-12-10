"""Collection of logged runs into the tidy table (nmu.analysis.collect), on a fake tree."""

from __future__ import annotations

import hashlib
import math

import pandas as pd
import pytest

import analysis_tree as tree
from nmu.analysis import collect as c
from nmu.queue.store import Job, QueueStore


@pytest.fixture
def fake(tmp_path):
    root = tmp_path / "data"
    expect = tree.build(root)
    log: list[str] = []
    df = c.collect(root, ratios=tree.RATIOS, log=log.append)
    return root, expect, df, log


def _row(df, model_id, eval_name=None):
    hit = df[df["id"] == model_id]
    if eval_name is not None:
        hit = hit[hit["eval"] == eval_name]
    assert len(hit) == 1, (model_id, eval_name, len(hit))
    return hit.iloc[0]


def test_parse_ids():
    t = c.parse_id("T-yolo11n-retain_r05_s2-e100")
    assert (t["kind"], t["model"], t["role"], t["rate"], t["seed"]) == ("T", "yolo11n", "retrain", 5, 2)
    a = c.parse_id("A-yolov8n-confusion_r10_s1-ft-ep5")
    assert (a["method"], a["setting"], a["ft_epochs"], a["flip_type"]) == ("ft", "ep5", 5, "confusion")
    k = c.parse_id("K-A-yolov8n-confusion_r10_s0-neggrad_plus-sel-nm_silu_noshift-calib-p50"
                   "-G1g5-neck-rec-retain_r10_s0")  # fmt: skip
    assert (k["method"], k["compression"], k["repair"], k["p"], k["design"], k["g"]) == (
        "neggrad_plus", "nm_silu_noshift", "calib", 0.5, "G1", 5)
    assert (k["region"], k["recovery"], k["recovery_view"], k["pipeline"]) == (
        "neck", True, "retain", "UM")
    q = c.parse_id("K-T-yolov8n-uniform_r10_s2-e100-int8-rec-uniform_r10_s2")
    assert (q["variant"], q["recovery_view"], q["pipeline"], q.get("p")) == ("int8", "own", "OM", None)
    u = c.parse_id("U-scrub-K-T-yolov8n-confusion_r10_s3-e100-fold-ar-p50-rec-retain_r10_s3")
    assert (u["kind"], u["pipeline"], u["method"], u["seed"]) == ("U", "MU", "scrub", 3)
    with pytest.raises(ValueError):
        c.parse_id("tune-yolov8n-confusion_r10_s0-ft-c0")


def test_ids_become_columns(fake):
    _, _, df, _ = fake
    kid = "K-A-yolov8n-confusion_r10_s2-scrub-sel-fold-ar-p50"
    row = _row(df, kid, "confusion_r10_s2")
    assert (row["kind"], row["model"], row["method"], row["variant"]) == ("K", "yolov8n", "scrub", "fold-ar")
    assert (row["seed"], row["rate"], row["flip_type"], row["p"]) == (2, 10, "confusion", 0.5)
    assert (row["ratio_label"], row["pipeline"], row["source_role"]) == ("strong", "UM", "unlearned")
    assert not bool(row["recovery"])
    assert row["eval_dir"] == f"checkpoints/K/{kid}/eval-confusion_r10_s2"
    assert row["agree_f1_cref"] == pytest.approx(0.8) and row["agree_f1_raw"] == pytest.approx(0.7)
    # A retraining model takes the flip type of its evaluation.
    r = _row(df, "T-yolov8n-retain_r10_s1-e100", "confusion_r10_s1")
    assert (r["role"], r["flip_type"], r["block"]) == ("retrain", "confusion", "T")


def test_shares_in_points(fake):
    _, expect, df, _ = fake
    row = _row(df, "A-yolov8n-confusion_r10_s3-ssd-sel", "confusion_r10_s3")
    assert row["forget_blp_pts"] == pytest.approx(100 * expect[("ssd", 3)]["forget_blp"])
    assert row["test_map_pts"] == pytest.approx(100 * expect[("ssd", 3)]["test_map"])
    assert row["mem_auc"] == pytest.approx(0.55)  # an AUC is not a share
    assert row["agree_f1_raw"] != row["agree_f1_raw"] or row["agree_f1_raw"] <= 1


def test_duplicates_keep_newest(fake):
    _, expect, df, log = fake
    rows = df[df["id"] == expect["dup_id"]]
    assert len(rows) == 1
    assert rows.iloc[0]["forget_blp_pts"] == pytest.approx(100 * expect[("ft", 0)]["forget_blp"])
    assert any(line.startswith("duplicate " + expect["dup_id"]) for line in log)


def test_skips_and_unfinished(fake):
    _, _, df, log = fake
    assert not df["id"].str.startswith("tune-").any()
    assert any("A-yolov8n-not-a-run" in line and "not a model ID" in line for line in log)
    assert "T-yolo11n-confusion_r10_s0-e100" not in set(df["id"])  # no DONE


def test_ratios_use_matching_retrain(fake):
    _, _, df, _ = fake
    for s in tree.SEEDS:
        retrain_wall = 7000.0 + 100 * s
        a = _row(df, f"A-yolov8n-confusion_r10_s{s}-scrub-sel", f"confusion_r10_s{s}")
        assert a["retrain_wall_s"] == pytest.approx(retrain_wall)
        assert a["time_ratio"] == pytest.approx(0.1)
        assert a["energy_ratio"] == pytest.approx((0.1 * retrain_wall / 40000) / (retrain_wall / 36000))
        o = _row(df, f"T-yolov8n-confusion_r10_s{s}-e100", f"confusion_r10_s{s}")
        assert o["time_ratio"] == pytest.approx(7600.0 / retrain_wall)
        # A compressed unlearned model: unlearning plus compression.
        k = _row(df, f"K-A-yolov8n-confusion_r10_s{s}-ssd-sel-fold-ar-p50", f"confusion_r10_s{s}")
        assert k["method_wall_s"] == pytest.approx(0.02 * retrain_wall + 5.0)
        assert k["time_ratio"] == pytest.approx((0.02 * retrain_wall + 5.0) / retrain_wall)
        assert math.isnan(k["energy_kwh"])  # compression logs no GPU energy: never zero


def test_missing_jobs(fake, tmp_path):
    root, _, _, _ = fake
    db = tmp_path / "queue.sqlite"
    store = QueueStore(db)
    store.add([Job(id="T-yolo11n-confusion_r10_s0-e100", block="T", cmd=["true"])])
    store.mark("T-yolo11n-confusion_r10_s0-e100", "failed", attempts=2)
    store.close()
    jobs = c.expected_jobs()
    repo = tmp_path / "repo"
    (repo / "configs" / "unlearn").mkdir(parents=True)
    (repo / "configs" / "unlearn" / "yolov8n-confusion.yaml").write_text(
        "model: yolov8n\nflip_type: confusion\nmethods:\n  ft: {selected: c0}\n")
    miss = c.missing(jobs, root, ratios={}, repo=repo, queue=c.queue_rows(db))
    ids = set(miss["job_id"])
    assert len({j.id for j in jobs}) > 1400
    # Finished in the fake tree: not missing.
    for done in ("T-yolov8n-confusion_r10_s0-e100", "T-yolov8n-retain_r10_s4-e100",
                 "A-yolov8n-confusion_r10_s0-eval-orig", "A-yolov8n-confusion_r10_s3-eval-retrain",
                 "A-yolov8n-confusion_r10_s2-scrub-sel", "A-yolov8n-confusion-tune-ft"):  # fmt: skip
        assert done not in ids, done
    # Not finished: listed, with the queue state.
    row = miss.set_index("job_id").loc["T-yolo11n-confusion_r10_s0-e100"]
    assert (row["queue_status"], row["attempts"], row["block"]) == ("failed", 2, "T")
    assert miss.set_index("job_id").loc["A-yolov8n-confusion-tune-scrub", "queue_status"] == "not in queue"
    assert "A-yolov8n-uniform_r10_s0-ft-sel" in ids
    # Mild and strong not decided: the jobs that need them say so.
    rr = miss.set_index("job_id").loc["C-RM-yolov8n-confusion_r10_s0-fold-ar-strong-rec"]
    assert "not decided" in rr["reason"]
    # Shared B and D jobs are listed once, as B;D.
    shared = miss[miss["job_id"] == "S-confusion_r10_s0-T-yolov8n-confusion_r10_s0-e100-fold-ar"]
    assert list(shared["block"]) == ["B;D"]


def test_missing_with_ratios(fake, tmp_path):
    root, _, _, _ = fake
    jobs = [j for j in c.expected_jobs() if j.id.startswith("S-confusion_r10_s0-A-yolov8n")]
    miss = c.missing(jobs, root, ratios=tree.RATIOS, repo=tmp_path, queue={})
    row = miss.set_index("job_id").loc["S-confusion_r10_s0-A-yolov8n-confusion_r10_s0-ft-sel-fold-ar"]
    # Only p = 0.5 (strong) exists in the fake tree: 1 of the 5 points is done.
    assert (row["outputs_done"], row["outputs_total"]) == (1, 5)
    assert row["first_missing"].startswith("checkpoints/K/K-A-yolov8n-confusion_r10_s0-ft-sel-fold-ar-p10/")


def test_queue_opened_read_only(tmp_path):
    db = tmp_path / "queue.sqlite"
    store = QueueStore(db)
    store.add([Job(id="X", block="T", cmd=["true"])])
    store.close()
    before = hashlib.sha256(db.read_bytes()).hexdigest()
    rows = c.queue_rows(db)
    assert rows["X"]["status"] == "waiting"
    assert hashlib.sha256(db.read_bytes()).hexdigest() == before
    assert c.queue_rows(tmp_path / "none.sqlite") == {}


def test_no_absolute_path(fake):
    from nmu.analysis.collect import has_absolute_path

    root, _, df, _ = fake
    assert not has_absolute_path(df)
    text = df.to_csv(index=False)
    assert str(root) not in text
    assert has_absolute_path(pd.DataFrame({"x": [str(root)]}))


def test_model_blocks():
    jobs = [j for j in c.expected_jobs() if j.block in ("B", "D")]
    blocks = c.model_blocks(jobs, tree.RATIOS)
    shared = "K-T-yolov8n-confusion_r10_s0-e100-fold-ar-p10"
    assert blocks[shared] == "B;D"
    assert blocks["K-A-yolov8n-confusion_r10_s3-ssd-sel-fold-ar-p50"] == "D"
