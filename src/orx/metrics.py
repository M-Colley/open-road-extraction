"""Per-tile metrics as raw counts, so aggregates and paired tests can be computed later.

Pixel IoU uses the label masks. Relaxed completeness, correctness, and quality follow
Wiedemann et al. (1998) on skeletons with a distance tolerance. The clDice score follows
Shit et al. (2021). Lengths are skeleton pixel counts. APLS (Van Etten et al., 2018) compares the
skeleton graph of the prediction with vector ground truth (`orx.graph`).
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import rasterio
import shapely
from rasterio.errors import NotGeoreferencedWarning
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


def _harmonic(a: float, b: float) -> float:
    if np.isnan(a) or np.isnan(b):
        return float("nan")
    return 2 * a * b / (a + b) if a + b > 0 else 0.0


def _f1(a: pd.Series, b: pd.Series, n_a: pd.Series, n_b: pd.Series) -> pd.Series:
    """Harmonic mean of a and b. NaN when both lengths n_a and n_b are 0, 0 when one is 0."""
    f = (2 * a * b / (a + b)).where(a + b > 0, 0.0)
    f = f.where((n_a > 0) & (n_b > 0), 0.0)
    return f.where((n_a > 0) | (n_b > 0))


def tile_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Per-tile metrics from the counts, with the conventions of docs/preregistration.md.

    IoU is undefined when neither mask has a road pixel. Relaxed F1 and clDice are undefined when
    both skeletons are empty and 0 when one of them is empty. APLS is copied when present.
    """
    out = pd.DataFrame({"id": df["id"]}) if "id" in df else pd.DataFrame(index=df.index)
    out["iou"] = df.tp / (df.tp + df.fp + df.fn).replace(0, np.nan)
    out["completeness"] = df.ref_matched / df.ref_len.replace(0, np.nan)
    out["correctness"] = df.ext_matched / df.ext_len.replace(0, np.nan)
    out["relaxed_f1"] = _f1(out.completeness, out.correctness, df.ref_len, df.ext_len)
    tprec = df.skel_pred_in_gt / df.skel_pred.replace(0, np.nan)
    tsens = df.skel_gt_in_pred / df.skel_gt.replace(0, np.nan)
    out["cldice"] = _f1(tprec, tsens, df.skel_pred, df.skel_gt)
    if "apls" in df:
        out["apls"] = df["apls"]
    return out


def tile_metrics(task: dict) -> dict:
    """Worker: the counts of one tile and, with ground truth lines, its APLS.

    `task` holds `id`, `prob` (uint8 road probability, 255 is 1), `mask` (label raster path),
    `threshold`, `tol_px`, and `ignore`. With `gt` (WKB centerlines in the raster's CRS), the
    proposal graph is the skeleton of the thresholded prediction on valid pixels, and
    `postprocess` holds optional keyword arguments of `orx.graph.postprocess`.
    """
    mask, transform = _read_label(task["mask"])
    prob = task["prob"]
    valid = mask != task["ignore"]
    pred = prob > task["threshold"] * 255
    out = {"id": task["id"]} | tile_counts(pred, mask == 1, task["tol_px"], valid)
    if task.get("gt") is not None:
        from orx.graph import apls, lines_to_graph, mask_to_graph, postprocess

        prop = mask_to_graph(pred & valid, transform)
        if task.get("postprocess"):
            prop = postprocess(prop, prob / 255.0, transform, **task["postprocess"])
        gt = lines_to_graph(shapely.get_parts(shapely.from_wkb(task["gt"])))
        out |= {
            "apls": apls(gt, prop),
            "gt_len_m": sum(d["length"] for _, _, d in gt.edges(data=True)),
            "prop_len_m": sum(d["length"] for _, _, d in prop.edges(data=True)),
        }
    return out


def first_above(level: float) -> int:
    """The smallest 8-bit value above `level`, as in `prob > level * 255`."""
    return int(np.floor(level * 255)) + 1


def tile_histogram(task: dict) -> np.ndarray:
    """Worker: the counts of each 8-bit probability on the road pixels (first row) and on the
    background pixels (second row) of one tile. `task` holds the keys of `tile_metrics`."""
    mask, _ = _read_label(task["mask"])
    road = mask == 1
    parts = (road, ~road & (mask != task["ignore"]))
    return np.stack([np.bincount(task["prob"][p], minlength=256) for p in parts])


def iou_curve(road: np.ndarray, background: np.ndarray, thresholds) -> np.ndarray:
    """The pooled IoU at each threshold from the summed histograms of `tile_histogram`."""
    first = [first_above(float(t)) for t in thresholds]
    above = [np.append(np.cumsum(h[::-1])[::-1], 0)[first] for h in (road, background)]
    return above[0] / (np.sum(road) + above[1])


def _read_label(path) -> tuple[np.ndarray, object]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        with rasterio.open(path) as src:
            return src.read(1), src.transform


def tile_apls_grid(task: dict) -> list[dict]:
    """Worker: APLS of one tile after `orx.graph.postprocess` at every point of `task["grid"]`.

    `task` holds the keys of `tile_metrics` with `gt`, and `grid`, a list of keyword dicts.
    """
    from orx.graph import apls, lines_to_graph, mask_to_graph, postprocess

    mask, transform = _read_label(task["mask"])
    prob = task["prob"]
    pred = (prob > task["threshold"] * 255) & (mask != task["ignore"])
    prop = mask_to_graph(pred, transform)
    gt = lines_to_graph(shapely.get_parts(shapely.from_wkb(task["gt"])))
    out = []
    for point in task["grid"]:
        g = postprocess(prop, prob / 255.0, transform, **point)
        out.append({"id": task["id"], **point, "apls": apls(gt, g)})
    return out


def summarize(df: pd.DataFrame) -> dict:
    """Pool counts over tiles. `*_tile_mean` averages the tiles where a metric is defined."""
    s = df.sum(numeric_only=True)
    scores = tile_scores(df)
    tprec = _div(s.skel_pred_in_gt, s.skel_pred)
    tsens = _div(s.skel_gt_in_pred, s.skel_gt)
    completeness, correctness = _div(s.ref_matched, s.ref_len), _div(s.ext_matched, s.ext_len)
    out = {
        "n_tiles": len(df),
        "iou": _div(s.tp, s.tp + s.fp + s.fn),
        "precision": _div(s.tp, s.tp + s.fp),
        "recall": _div(s.tp, s.tp + s.fn),
        "tile_iou_mean": float(scores.iou.mean()),
        "completeness": completeness,
        "correctness": correctness,
        "relaxed_f1": _harmonic(completeness, correctness),
        "quality": _div(s.ext_matched, s.ext_len + s.ref_len - s.ref_matched),
        "cldice": _harmonic(tprec, tsens),
        # Road pixels per skeleton pixel: the mean road width in pixels. Skeleton pixel counts
        # undercount diagonal lengths, so the width reads up to sqrt(2) times high on diagonals.
        "pred_width_px": _div(s.tp + s.fp, s.skel_pred),
        "label_width_px": _div(s.tp + s.fn, s.skel_gt),
        "relaxed_f1_tile_mean": float(scores.relaxed_f1.mean()),
        "cldice_tile_mean": float(scores.cldice.mean()),
    }
    if "apls" in scores:
        out |= {
            "apls_tile_mean": float(scores.apls.mean()),
            "apls_n": int(scores.apls.notna().sum()),
        }
    return out
