"""Forget, retain and control sets (spec Section 7.2).

Every property test runs twice: on a synthetic source (fast, in ``pixi run test``)
and on the real VOC splits and labels (marked ``slow``, needs the data disk).
The partner map here is a fixed synthetic one, never the real release file.
"""

import functools

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from nmu import flips

PM = {c: c ^ 1 for c in range(20)}  # pairs (0, 1), (2, 3), ..., (18, 19)
RATES = (0.05, 0.10, 0.20)
SEEDS = (0, 1, 2)
TYPES = ("uniform", "confusion")
VOC_SIZES = {0.01: 149, 0.05: 745, 0.10: 1490, 0.20: 2979}


def _synthetic_source(n_train=10_000, n_val=600, n_test=300, empty=0.03, seed=2026):
    """Random labels with realistic IDs. About 3% of images have no box."""
    rng = np.random.default_rng(seed)
    ids = [f"voc07_{i:06d}" for i in range(n_train // 2)]
    ids += [f"voc12_2008_{i:06d}" for i in range(n_train - n_train // 2)]
    val = [f"voc12_2011_{i:06d}" for i in range(n_val)]
    test = [f"voc07_{i:06d}" for i in range(n_train, n_train + n_test)]
    labels = {}
    for image_id in ids + val:
        n = 0 if rng.random() < empty else int(rng.integers(1, 7))
        arr = np.zeros((n, 5), np.float32)
        arr[:, 0] = rng.integers(0, 20, n)
        arr[:, 1:] = rng.random((n, 4), dtype=np.float32)
        labels[image_id] = arr
    return flips.Source(train=tuple(sorted(ids)), val=tuple(sorted(val)), test=tuple(test),
                        labels=labels)  # fmt: skip


SYNTH = _synthetic_source()


@pytest.fixture(scope="module", params=["synthetic", pytest.param("voc", marks=pytest.mark.slow)])
def source(request):
    return SYNTH if request.param == "synthetic" else flips.voc_source()


@functools.cache
def _fs(source, flip_type, rate, seed):
    return flips.make_flipset(flip_type, rate, seed, PM if flip_type == "confusion" else None,
                              source=source)  # fmt: skip


@functools.cache
def _control(source, flip_type, seed):
    return flips.make_control(flip_type, seed, PM if flip_type == "confusion" else None,
                              source=source)  # fmt: skip


def _all_sets(source):
    sets = [_fs(source, t, r, s) for t in TYPES for r in RATES for s in SEEDS]
    sets += [_fs(source, "confusion", 0.10, s) for s in (3, 4)]
    sets += [_control(source, t, s) for t in TYPES for s in range(5)]
    return sets


# ------------------------------------------------------------------ sizes and selection


def test_n_forget_formula():
    assert [flips.n_forget(r, 14_896) for r in (0.01, 0.05, 0.10, 0.20)] == [149, 745, 1490, 2979]
    assert flips.n_forget(0.5, 3) == 2  # floor(1.5 + 0.5): halves round up
    assert flips.n_forget(0.25, 6) == 2  # floor(1.5 + 0.5)
    assert flips.n_forget(0.1, 4) == 0  # floor(0.4 + 0.5)


def test_sizes(source):
    for rate in RATES:
        n = len(_fs(source, "uniform", rate, 0).forget_ids)
        assert n == flips.n_forget(rate, len(source.train))
        if source is not SYNTH:
            assert n == VOC_SIZES[rate]
            assert len(source.train) == 14_896


def test_selection_by_hand(source):
    """Re-implement the selection rule of the spec, word by word."""
    eligible = sorted(i for i in source.train if len(source.labels[i]) > 0)
    for seed in SEEDS:
        rng = np.random.default_rng([seed, 0])
        perm = rng.permutation(eligible)
        for rate in RATES:
            n_f = int(np.floor(rate * len(source.train) + 0.5))
            want = tuple(sorted(perm[:n_f].tolist()))
            assert flips.select_forget(rate, seed, source=source) == want
            assert _fs(source, "uniform", rate, seed).forget_ids == want


def test_uniform_rule_by_hand(source):
    """Re-implement the uniform flip rule of the spec, box by box."""
    fs = _fs(source, "uniform", 0.05, 1)
    rng_u = np.random.default_rng([1, 1])
    want = []
    for image_id in sorted(fs.forget_ids):
        for row in source.labels[image_id]:
            true = int(row[0])
            k = int(rng_u.integers(0, 19))
            want.append(k if k < true else k + 1)
    assert fs.bad_labels["cls_bad"].tolist() == want

    ctrl = _control(source, "uniform", 2)
    rng_c = np.random.default_rng([2, 2])
    want = []
    for image_id in ctrl.forget_ids:
        for row in source.labels[image_id]:
            k = int(rng_c.integers(0, 19))
            want.append(k if k < int(row[0]) else k + 1)
    assert ctrl.bad_labels["cls_bad"].tolist() == want


def test_eligible_only():
    empty = {i for i in SYNTH.train if len(SYNTH.labels[i]) == 0}
    assert empty  # the synthetic source has images without boxes
    for fs in _all_sets(SYNTH):
        assert not empty & set(fs.forget_ids)
    ctrl = _control(SYNTH, "uniform", 0)
    assert set(ctrl.forget_ids) == {i for i in SYNTH.val if len(SYNTH.labels[i]) > 0}


def test_too_large_is_error():
    labels = {f"a{i}": np.zeros((0, 5), np.float32) for i in range(10)}
    labels["a0"] = np.array([[3, 0.5, 0.5, 0.1, 0.1]], np.float32)
    small = flips.Source(train=tuple(sorted(labels)), val=(), test=(), labels=labels)
    assert len(flips.make_flipset("uniform", 0.10, 0, source=small).forget_ids) == 1
    with pytest.raises(ValueError, match="eligible"):
        flips.make_flipset("uniform", 0.20, 0, source=small)
    empty = flips.make_control("uniform", 0, source=small)  # no validation images
    assert empty.forget_ids == () and empty.bad_labels.empty
    assert flips.flip_labels(empty, source=small) == {}


def test_nested_rates(source):
    for seed in SEEDS:
        s5, s10, s20 = (set(_fs(source, "uniform", r, seed).forget_ids) for r in RATES)
        assert s5 < s10 < s20


def test_types_share_images(source):
    for rate in RATES:
        for seed in SEEDS:
            ids = _fs(source, "uniform", rate, seed).forget_ids
            assert _fs(source, "confusion", rate, seed).forget_ids == ids
            assert ids == tuple(sorted(set(source.train) - set(flips.retain_ids(rate, seed,
                                                                                  source=source))))  # fmt: skip
    for seed in range(5):
        assert _control(source, "uniform", seed).forget_ids == _control(
            source, "confusion", seed).forget_ids  # fmt: skip


def test_seeds_differ(source):
    a = set(_fs(source, "uniform", 0.10, 0).forget_ids)
    b = set(_fs(source, "uniform", 0.10, 1).forget_ids)
    assert a != b
    assert len(a & b) < 0.3 * len(a)  # independent draws overlap by about 10%


# ------------------------------------------------------------------ the bad labels


def test_every_box_changes(source):
    for fs in _all_sets(source):
        df = fs.bad_labels
        assert (df["cls_bad"] != df["cls_true"]).all(), fs.flip_id
        assert df["cls_bad"].between(0, 19).all()
        assert tuple(df["image_id"].unique()) == fs.forget_ids
        for image_id, group in df.groupby("image_id", sort=True):
            clean = source.labels[image_id]
            assert len(group) == len(clean) > 0
            assert group["box_index"].tolist() == list(range(len(clean)))
            assert group["cls_true"].tolist() == clean[:, 0].astype(int).tolist()


def test_confusion_map(source):
    for fs in _all_sets(source):
        if fs.flip_type == "confusion":
            df = fs.bad_labels
            assert (df["cls_bad"] == df["cls_true"].map(PM)).all(), fs.flip_id


def test_uniform_spread(source):
    df = _fs(source, "uniform", 0.20, 0).bad_labels
    tested = 0
    for true, group in df.groupby("cls_true"):
        if len(group) < 100:
            continue
        tested += 1
        others = [c for c in range(20) if c != true]
        counts = group["cls_bad"].value_counts().reindex(others, fill_value=0)
        assert set(group["cls_bad"]) == set(others), true
        assert stats.chisquare(counts.to_numpy()).pvalue > 0.001, true
    assert tested >= 10


def test_boxes_unchanged(source):
    for fs in _all_sets(source):
        df = fs.bad_labels
        clean = np.concatenate([source.labels[i] for i in fs.forget_ids])
        np.testing.assert_allclose(df[["x", "y", "w", "h"]].to_numpy(), clean[:, 1:], rtol=0,
                                   atol=1e-6)  # fmt: skip


def test_flip_labels(source):
    for fs in (_fs(source, "uniform", 0.05, 0), _fs(source, "confusion", 0.10, 3),
               _control(source, "uniform", 4)):  # fmt: skip
        got = flips.flip_labels(fs, source=source)
        assert list(got) == list(fs.forget_ids)
        bad = fs.bad_labels.groupby("image_id")["cls_bad"].apply(list).to_dict()
        for image_id, arr in got.items():
            clean = source.labels[image_id]
            assert arr.dtype == np.float32 and arr.shape == clean.shape
            np.testing.assert_array_equal(arr[:, 1:], clean[:, 1:])  # boxes exactly clean
            assert arr[:, 0].astype(int).tolist() == bad[image_id]
            assert (arr[:, 0] != clean[:, 0]).all()


def test_flip_labels_checks_clean_labels():
    fs = _fs(SYNTH, "uniform", 0.05, 0)
    labels = dict(SYNTH.labels)
    moved = labels[fs.forget_ids[3]].copy()
    moved[0, 1] += 0.01  # the clean labels changed after the flip set was made
    labels[fs.forget_ids[3]] = moved
    other = flips.Source(train=SYNTH.train, val=SYNTH.val, test=SYNTH.test, labels=labels)
    with pytest.raises(ValueError, match=fs.forget_ids[3]):
        flips.flip_labels(fs, source=other)


def test_source_labels_read_only(source):
    with pytest.raises(ValueError):
        source.labels[source.train[0]][0, 0] = 99


# ------------------------------------------------------------------ sets and splits


def test_partition(source):
    train, val, test = set(source.train), set(source.val), set(source.test)
    for rate in RATES:
        for seed in SEEDS:
            forget = set(_fs(source, "uniform", rate, seed).forget_ids)
            retain = flips.retain_ids(rate, seed, source=source)
            assert retain == sorted(retain)
            assert forget | set(retain) == train
            assert not forget & set(retain)
            assert len(forget) + len(retain) == len(train)
    for fs in _all_sets(source):
        ids = set(fs.forget_ids)
        assert not ids & test
        assert ids <= (val if fs.is_control else train), fs.flip_id
    if source is not SYNTH:
        assert not train & test and not val & test and not train & val


def test_reproducible(source):
    for flip_type, rate, seed in (("uniform", 0.10, 0), ("confusion", 0.05, 2)):
        pm = PM if flip_type == "confusion" else None
        a = flips.make_flipset(flip_type, rate, seed, pm, source=source)
        b = flips.make_flipset(flip_type, rate, seed, dict(pm) if pm else None, source=source)
        pd.testing.assert_frame_equal(a.bad_labels, b.bad_labels)
        assert a == b
    pd.testing.assert_frame_equal(
        flips.make_control("uniform", 3, source=source).bad_labels,
        flips.make_control("uniform", 3, source=source).bad_labels,
    )


# ------------------------------------------------------------------ names and arguments


def test_flip_ids():
    assert _fs(SYNTH, "uniform", 0.05, 0).flip_id == "uniform_r05_s0"
    assert _fs(SYNTH, "confusion", 0.10, 3).flip_id == "confusion_r10_s3"
    assert _fs(SYNTH, "uniform", 0.20, 2).flip_id == "uniform_r20_s2"
    assert _control(SYNTH, "confusion", 4).flip_id == "control_confusion_s4"
    assert _control(SYNTH, "uniform", 0).rate == 1.0
    for name, parsed in (
        ("uniform_r05_s0", ("uniform", 0.05, 0)),
        ("confusion_r10_s12", ("confusion", 0.10, 12)),
        ("control_uniform_s4", ("uniform", 1.0, 4)),
    ):
        assert flips.parse_flip_id(name) == parsed
    for bad in ("uniform_r5_s0", "uniform_r05_s01", "random_r05_s0", "retain_r05_s0", "x"):
        with pytest.raises(ValueError):
            flips.parse_flip_id(bad)


def test_study_ids():
    ids = flips.study_flip_ids()
    assert len(ids) == 20 and len(set(ids)) == 20
    assert "confusion_r10_s4" in ids and "uniform_r10_s3" not in ids
    assert flips.study_retain() == [(r, s) for r in RATES for s in SEEDS] + [(0.10, 3), (0.10, 4)]
    assert flips.study_controls() == [(t, s) for t in TYPES for s in range(5)]


def test_bad_arguments():
    for kwargs in (
        {"flip_type": "random", "rate": 0.05, "seed": 0},
        {"flip_type": "uniform", "rate": 0.123, "seed": 0},
        {"flip_type": "uniform", "rate": 0.0, "seed": 0},
        {"flip_type": "uniform", "rate": 1.0, "seed": 0},
        {"flip_type": "uniform", "rate": 0.05, "seed": -1},
        {"flip_type": "uniform", "rate": 0.05, "seed": 1.5},
        {"flip_type": "confusion", "rate": 0.05, "seed": 0},  # no partner map
        {"flip_type": "confusion", "rate": 0.05, "seed": 0, "partner_map": {0: 1}},
    ):
        with pytest.raises((ValueError, TypeError)):
            flips.make_flipset(**kwargs, source=SYNTH)
    with pytest.raises(ValueError, match="partner_map"):
        flips.make_control("confusion", 0, source=SYNTH)


def test_flipset_refuses_unchanged_box():
    fs = _fs(SYNTH, "uniform", 0.05, 0)
    df = fs.bad_labels.copy()
    df.loc[0, "cls_bad"] = df.loc[0, "cls_true"]
    with pytest.raises(ValueError, match="keeps its class"):
        flips.FlipSet(fs.flip_type, fs.rate, fs.seed, fs.forget_ids, df)
    with pytest.raises(ValueError, match="sorted"):
        flips.FlipSet(fs.flip_type, fs.rate, fs.seed, fs.forget_ids[::-1], fs.bad_labels)
