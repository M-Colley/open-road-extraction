"""Per-tile metrics as raw counts, so aggregates and paired tests can be computed later.

Pixel IoU uses the label masks. Relaxed completeness, correctness, and quality follow
Wiedemann et al. (1998) on skeletons with a distance tolerance. The clDice score follows
Shit et al. (2021). Lengths are skeleton pixel counts.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import ndimage
from skimage.morphology import skeletonize


def _div(a: float, b: float) -> float:
    return float(a) / float(b) if b else float("nan")


def confusion_counts(pred: np.ndarray, gt: np.ndarray, valid: np.ndarray | None = None) -> dict:
    if valid is None:
        valid = np.ones_like(gt, dtype=bool)
    p, g = pred & valid, gt & valid
    return {
        "tp": int((p & g).sum()),
        "fp": int((p & ~g).sum()),
        "fn": int((~p & g).sum()),
        "tn": int((~p & ~g & valid).sum()),
    }


def _distance_to(mask: np.ndarray) -> np.ndarray:
    if not mask.any():
        return np.full(mask.shape, np.inf)
    return ndimage.distance_transform_edt(~mask)


def relaxed_counts(
    pred: np.ndarray, gt: np.ndarray, tol_px: float, valid: np.ndarray | None = None
) -> dict:
    sp, sg = skeletonize(pred), skeletonize(gt)
    if valid is not None:
        sp, sg = sp & valid, sg & valid
    dp, dg = _distance_to(sp), _distance_to(sg)
    return {
        "ref_len": int(sg.sum()),
        "ref_matched": int((sg & (dp <= tol_px)).sum()),
        "ext_len": int(sp.sum()),
        "ext_matched": int((sp & (dg <= tol_px)).sum()),
    }


def cldice_counts(pred: np.ndarray, gt: np.ndarray, valid: np.ndarray | None = None) -> dict:
    sp, sg = skeletonize(pred), skeletonize(gt)
    if valid is not None:
        sp, sg = sp & valid, sg & valid
    return {
        "skel_pred": int(sp.sum()),
        "skel_pred_in_gt": int((sp & gt).sum()),
        "skel_gt": int(sg.sum()),
        "skel_gt_in_pred": int((sg & pred).sum()),
    }


def tile_counts(
    pred: np.ndarray, gt: np.ndarray, tol_px: float, valid: np.ndarray | None = None
) -> dict:
    pred, gt = pred.astype(bool), gt.astype(bool)
    return (
        confusion_counts(pred, gt, valid)
        | relaxed_counts(pred, gt, tol_px, valid)
        | cldice_counts(pred, gt, valid)
    )


def summarize(df: pd.DataFrame) -> dict:
    """Pool counts over tiles. `tile_iou_mean` averages tiles with a defined IoU."""
    s = df.sum(numeric_only=True)
    tile_iou = df.tp / (df.tp + df.fp + df.fn).replace(0, np.nan)
    tprec = _div(s.skel_pred_in_gt, s.skel_pred)
    tsens = _div(s.skel_gt_in_pred, s.skel_gt)
    return {
        "n_tiles": len(df),
        "iou": _div(s.tp, s.tp + s.fp + s.fn),
        "precision": _div(s.tp, s.tp + s.fp),
        "recall": _div(s.tp, s.tp + s.fn),
        "tile_iou_mean": float(tile_iou.mean()),
        "completeness": _div(s.ref_matched, s.ref_len),
        "correctness": _div(s.ext_matched, s.ext_len),
        "quality": _div(s.ext_matched, s.ext_len + s.ref_len - s.ref_matched),
        "cldice": _div(2 * tprec * tsens, tprec + tsens),
        # Road pixels per skeleton pixel: the mean road width in pixels. Skeleton pixel counts
        # undercount diagonal lengths, so the width reads up to sqrt(2) times high on diagonals.
        "pred_width_px": _div(s.tp + s.fp, s.skel_pred),
        "label_width_px": _div(s.tp + s.fn, s.skel_gt),
    }
