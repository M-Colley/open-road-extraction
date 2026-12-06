import math

import numpy as np
import pandas as pd

from orx.metrics import cldice_counts, confusion_counts, summarize, tile_counts, tile_scores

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


def _counts() -> pd.DataFrame:
    zero = dict(tp=0, fp=0, fn=0, tn=9)
    rows = [
        # Nothing predicted, nothing labelled: IoU, relaxed F1, and clDice are undefined.
        zero
        | dict(ref_len=0, ref_matched=0, ext_len=0, ext_matched=0)
        | dict(skel_pred=0, skel_pred_in_gt=0, skel_gt=0, skel_gt_in_pred=0),
        # Only the prediction has a skeleton: both scores are 0.
        dict(tp=0, fp=5, fn=0, tn=4, ref_len=0, ref_matched=0, ext_len=5, ext_matched=0)
        | dict(skel_pred=5, skel_pred_in_gt=0, skel_gt=0, skel_gt_in_pred=0),
        # Completeness 0.6, correctness 0.5. clDice precision 0.8, sensitivity 0.4.
        dict(tp=2, fp=1, fn=1, tn=5, ref_len=10, ref_matched=6, ext_len=6, ext_matched=3)
        | dict(skel_pred=10, skel_pred_in_gt=8, skel_gt=10, skel_gt_in_pred=4),
        # Both skeletons exist and nothing matches: both scores are 0.
        dict(tp=0, fp=2, fn=2, tn=5, ref_len=4, ref_matched=0, ext_len=4, ext_matched=0)
        | dict(skel_pred=4, skel_pred_in_gt=0, skel_gt=4, skel_gt_in_pred=0),
    ]
    return pd.DataFrame(rows).assign(id=list("abcd"))


def test_tile_scores_conventions():
    sc = tile_scores(_counts())
    assert math.isnan(sc.iou[0])
    assert sc.iou[2] == 0.5
    assert sc.iou[3] == 0.0
    rel, cl = sc.relaxed_f1, sc.cldice
    assert math.isnan(rel[0]) and math.isnan(cl[0])
    assert rel[1] == 0.0 and cl[1] == 0.0
    assert math.isclose(rel[2], 2 * 0.6 * 0.5 / 1.1)
    assert math.isclose(cl[2], 2 * 0.8 * 0.4 / 1.2)
    assert rel[3] == 0.0 and cl[3] == 0.0
    assert "apls" not in sc


def test_summarize_tile_means_and_apls():
    df = _counts()
    s = summarize(df)
    assert math.isclose(s["relaxed_f1_tile_mean"], (2 * 0.6 * 0.5 / 1.1) / 3)
    assert math.isclose(s["cldice_tile_mean"], (2 * 0.8 * 0.4 / 1.2) / 3)
    comp, corr = 6 / 14, 3 / 15
    assert math.isclose(s["relaxed_f1"], 2 * comp * corr / (comp + corr))
    assert "apls_tile_mean" not in s
    s = summarize(df.assign(apls=[np.nan, 0.5, 1.0, np.nan]))
    assert math.isclose(s["apls_tile_mean"], 0.75)
    assert s["apls_n"] == 2
