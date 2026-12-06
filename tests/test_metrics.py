import math

import numpy as np
import pandas as pd

from orx.metrics import cldice_counts, confusion_counts, summarize, tile_counts

TOL = 3.33


def _line(row: int, size: int = 64, width: int = 1) -> np.ndarray:
    m = np.zeros((size, size), bool)
    m[row : row + width, 8:56] = True
    return m


def _summary(pred, gt, valid=None):
    return summarize(pd.DataFrame([tile_counts(pred, gt, TOL, valid)]))


def test_confusion_counts_hand_made():
    pred = np.array([[1, 1, 0, 0], [1, 0, 0, 0]], bool)
    gt = np.array([[1, 0, 1, 0], [1, 0, 0, 1]], bool)
    assert confusion_counts(pred, gt) == {"tp": 2, "fp": 1, "fn": 2, "tn": 3}


def test_confusion_counts_exclude_invalid():
    pred = np.array([[1, 1, 0, 0]], bool)
    gt = np.array([[1, 0, 1, 0]], bool)
    valid = np.array([[1, 0, 1, 1]], bool)
    assert confusion_counts(pred, gt, valid) == {"tp": 1, "fp": 0, "fn": 1, "tn": 1}


def test_identical_masks_iou_one():
    m = _line(30, width=5)
    assert _summary(m, m)["iou"] == 1.0


def test_disjoint_masks_iou_zero():
    assert _summary(_line(10, width=3), _line(40, width=3))["iou"] == 0.0


def test_relaxed_within_tolerance():
    s = _summary(_line(22), _line(20))
    assert s["completeness"] == 1.0
    assert s["correctness"] == 1.0
    assert s["quality"] == 1.0


def test_relaxed_outside_tolerance():
    s = _summary(_line(28), _line(20))
    assert s["completeness"] == 0.0
    assert s["correctness"] == 0.0


def test_empty_prediction():
    s = _summary(np.zeros((64, 64), bool), _line(20))
    assert s["completeness"] == 0.0
    assert math.isnan(s["correctness"])


def test_cldice_identical():
    m = _line(30, width=5)
    assert _summary(m, m)["cldice"] == 1.0


def test_cldice_counts_identical_masks():
    c = cldice_counts(_line(30, width=5), _line(30, width=5))
    assert c["skel_pred"] == c["skel_pred_in_gt"] == c["skel_gt"] == c["skel_gt_in_pred"] > 0


def test_valid_mask_excluded_in_tile_counts():
    gt = _line(20, width=3)
    pred = np.zeros_like(gt)
    valid = np.ones_like(gt)
    valid[:, :32] = False
    full = tile_counts(pred, gt, TOL)
    masked = tile_counts(pred, gt, TOL, valid)
    assert masked["fn"] < full["fn"]
    assert masked["tp"] + masked["fp"] + masked["fn"] + masked["tn"] == valid.sum()


def test_summarize_pools_counts():
    rows = [
        {"tp": 10, "fp": 0, "fn": 0},
        {"tp": 0, "fp": 10, "fn": 10},
        {"tp": 0, "fp": 0, "fn": 0},
    ]
    df = pd.DataFrame(rows).assign(
        ref_len=10,
        ref_matched=[10, 0, 0],
        ext_len=10,
        ext_matched=[10, 0, 0],
        skel_pred=10,
        skel_pred_in_gt=[10, 0, 0],
        skel_gt=10,
        skel_gt_in_pred=[10, 0, 0],
    )
    s = summarize(df)
    assert s["n_tiles"] == 3
    assert s["iou"] == 10 / 30
    assert s["precision"] == 10 / 20
    assert s["recall"] == 10 / 20
    assert s["tile_iou_mean"] == 0.5  # the empty tile has an undefined IoU and is skipped
    assert s["completeness"] == 10 / 30
    assert s["correctness"] == 10 / 30
    assert math.isclose(s["quality"], 10 / (30 + 30 - 10))
    assert math.isclose(s["cldice"], 1 / 3)
    assert math.isclose(s["pred_width_px"], 20 / 30)
    assert math.isclose(s["label_width_px"], 20 / 30)
