"""Pure metric functions of ``nmu.eval.core``, on hand-made arrays with known answers."""

import math

import numpy as np
import pytest

from nmu.eval import core

NC = 20


def one_hot(classes, nc=NC, value=0.9):
    scores = np.zeros((len(classes), nc), dtype=np.float32)
    scores[np.arange(len(classes)), classes] = value
    return scores


# --- match_boxes -------------------------------------------------------------


def test_match_picks_highest_score():
    gt = np.array([[0, 0, 100, 100]], dtype=np.float32)
    pred = np.array(
        [
            [0, 0, 100, 60],  # IoU 0.6, top score 0.8
            [0, 0, 100, 90],  # IoU 0.9, top score 0.5
            [300, 300, 400, 400],  # no overlap, top score 0.99
        ],
        dtype=np.float32,
    )
    scores = np.zeros((3, NC), dtype=np.float32)
    scores[0, 3] = 0.8
    scores[1, 5] = 0.5
    scores[2, 7] = 0.99
    assert core.match_boxes(gt, pred, scores).tolist() == [0]


def test_match_none():
    gt = np.array([[0, 0, 100, 100], [200, 200, 300, 300]], dtype=np.float32)
    # IoU 0.4 with the first box, 0 with the second
    pred = np.array([[0, 0, 100, 40]], dtype=np.float32)
    scores = one_hot([2])
    assert core.match_boxes(gt, pred, scores).tolist() == [-1, -1]
    empty = core.match_boxes(gt, np.zeros((0, 4), np.float32), np.zeros((0, NC), np.float32))
    assert empty.tolist() == [-1, -1]
    assert core.match_boxes(np.zeros((0, 4), np.float32), pred, scores).shape == (0,)


def test_match_threshold_is_inclusive():
    gt = np.array([[0, 0, 100, 100]], dtype=np.float32)
    pred = np.array([[0, 0, 100, 50]], dtype=np.float32)  # IoU exactly 0.5
    assert core.match_boxes(gt, pred, one_hot([1])).tolist() == [0]


def test_match_each_box_on_its_own():
    """Two boxes may share one prediction: matching is not one-to-one."""
    gt = np.array([[0, 0, 100, 100], [0, 0, 100, 90], [500, 500, 600, 600]], dtype=np.float32)
    pred = np.array([[0, 0, 100, 95], [500, 500, 600, 610]], dtype=np.float32)
    assert core.match_boxes(gt, pred, one_hot([0, 1])).tolist() == [0, 0, 1]


# --- preference_share and wrong_share ---------------------------------------------


def test_preference_share():
    scores = np.array(
        [
            [0.9, 0.1, 0.0],  # a=0 beats b=1
            [0.2, 0.7, 0.0],  # a=1 beats b=0
            [0.0, 0.3, 0.6],  # a=2 beats b=1
            [0.5, 0.5, 0.0],  # tie: a does not beat b
        ],
        dtype=np.float32,
    )
    cls_a = np.array([0, 1, 2, 0])
    cls_b = np.array([1, 0, 1, 1])
    assert core.preference_share(scores, cls_a, cls_b) == 0.75


def test_preference_share_empty_is_nan():
    assert math.isnan(core.preference_share(np.zeros((0, NC)), np.zeros(0, int), np.zeros(0, int)))


def test_wrong_share():
    scores = np.array(
        [
            [0.9, 0.1, 0.0],  # true 0 is highest: right
            [0.2, 0.7, 0.8],  # true 1, class 2 is higher: wrong
            [0.6, 0.0, 0.6],  # true 2, class 0 ties: not wrong
            [0.1, 0.3, 0.2],  # true 2, class 1 is higher: wrong
            [0.0, 0.0, 0.0],  # true 0, all zero: not wrong
        ],
        dtype=np.float32,
    )
    assert core.wrong_share(scores, np.array([0, 1, 2, 2, 0])) == 0.4
    assert math.isnan(core.wrong_share(np.zeros((0, 3)), np.zeros(0, int)))


# --- auc_from_losses --------------------------------------------------------------


def test_auc_identical_is_half():
    rng = np.random.default_rng(0)
    forget = rng.gamma(2.0, 1.0, size=1000)
    control = rng.gamma(2.0, 1.0, size=1000)
    assert abs(core.auc_from_losses(forget, control) - 0.5) < 0.05
    assert core.auc_from_losses(forget, forget) == pytest.approx(0.5, abs=1e-12)
    assert core.auc_from_losses(np.full(10, 0.1), np.full(20, 5.0)) == 1.0
    assert core.auc_from_losses(np.full(10, 5.0), np.full(20, 0.1)) == 0.0


def test_auc_needs_both_sets():
    assert math.isnan(core.auc_from_losses(np.zeros(0), np.ones(3)))


# --- agreement_f1 -----------------------------------------------------------------


def dets(rows):
    return np.array(rows, dtype=np.float32).reshape(-1, 6)


def test_agreement_self_is_one():
    a = [
        dets([[0, 0, 10, 10, 0.9, 1], [20, 20, 40, 40, 0.5, 3]]),
        dets([]),
        dets([[5, 5, 50, 50, 0.3, 0]]),
    ]
    assert core.agreement_f1(a, a) == 1.0
    b = [dets([[100, 100, 110, 110, 0.9, 1]]), dets([[0, 0, 10, 10, 0.9, 2]]), dets([])]
    assert core.agreement_f1(a, b) == 0.0
    assert core.agreement_f1([dets([]), dets([])], [dets([]), dets([])]) == 1.0


def test_agreement_needs_same_class_and_iou():
    a = [dets([[0, 0, 10, 10, 0.9, 1]])]
    assert core.agreement_f1(a, [dets([[0, 0, 10, 10, 0.9, 2]])]) == 0.0  # other class
    assert core.agreement_f1(a, [dets([[0, 0, 10, 4, 0.9, 1]])]) == 0.0  # IoU 0.4
    assert core.agreement_f1(a, [dets([[0, 0, 10, 5, 0.9, 1]])]) == 1.0  # IoU 0.5


def test_agreement_is_one_to_one():
    """Two model boxes on one reference box: one match, F1 = 2 * 1 / (2 + 1)."""
    a = [dets([[0, 0, 10, 10, 0.9, 1], [0, 0, 10, 9, 0.8, 1]])]
    b = [dets([[0, 0, 10, 10, 0.7, 1]])]
    assert core.agreement_f1(a, b) == pytest.approx(2 / 3)
    assert core.agreement_f1(b, a) == pytest.approx(2 / 3)


def test_agreement_greedy_takes_best_iou_first():
    """Model box 0 overlaps both reference boxes. Greedy by IoU gives it to the better one."""
    a = [dets([[0, 0, 10, 10, 0.9, 1], [0, 0, 10, 6, 0.9, 1]])]
    b = [dets([[0, 0, 10, 8, 0.9, 1], [0, 0, 10, 10, 0.9, 1]])]
    # IoU(a0, b1) = 1.0 first, then IoU(a1, b0) = 0.75. Two matches.
    assert core.agreement_f1(a, b) == 1.0


def test_agreement_mean_over_images():
    a = [dets([[0, 0, 10, 10, 0.9, 1]]), dets([[0, 0, 10, 10, 0.9, 1]])]
    b = [dets([[0, 0, 10, 10, 0.9, 1]]), dets([])]
    assert core.agreement_f1(a, b) == 0.5


def test_agreement_lists_must_align():
    with pytest.raises(ValueError):
        core.agreement_f1([dets([])], [dets([]), dets([])])
