"""Track B metrics per tile and pooled over tiles.

Per layer: pixel counts on labelled pixels. Lane lines (L1): skeleton pixels matched within 1 and
3 px (`orx.metrics.relaxed_counts`). Crossings, stop lines, and arrows (L2 to L4): connected
components after a morphological closing, matched one to one at IoU >= 0.5. Components under
`MIN_INSTANCE_PX` pixels are dropped on both sides. Predicted components with half or more of their
pixels without a label are dropped. This module avoids torch, so evaluation workers start fast.
"""

from __future__ import annotations

import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import rasterio
from rasterio.errors import NotGeoreferencedWarning
from scipy import ndimage

from orx.metrics import _f1, _harmonic, confusion_counts, relaxed_counts

LAYERS = ("surface", "line", "crossing", "stop", "arrow")
FLAT_CLASSES = ("background", "surface", "line", "crossing", "stop", "arrow")
FLAT_ORDER = ((4, 5), (3, 4), (1, 2), (2, 3), (0, 1))  # (layer, class), first positive wins
INSTANCE_LAYERS = {2: 4, 3: 3, 4: 2}  # layer: closing radius in px; 3 px joins give-way teeth
MIN_INSTANCE_PX = 20  # 0.13 m2 at 8 cm
LINE_TOLS = (1, 3)
IGNORE = 255


def read_label(path: Path) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        with rasterio.open(path) as src:
            return src.read()


def flat_classes(t: np.ndarray, ignore: int = IGNORE) -> np.ndarray:
    """(5, H, W) layer labels to (H, W) flat classes; the numpy twin of
    `orx.markings.flat_target`."""
    cls = np.zeros(t.shape[1:], np.uint8)
    decided = np.zeros(t.shape[1:], bool)
    unknown = np.zeros_like(decided)
    for k, c in FLAT_ORDER:
        pos = (t[k] == 1) & ~decided & ~unknown
        cls[pos] = c
        decided |= pos
        unknown |= (t[k] == ignore) & ~decided
    cls[unknown] = ignore
    return cls


def _tile_frequencies(path: str) -> np.ndarray:
    """Positive and labelled pixels per layer, then pixels per flat class."""
    t = read_label(Path(path))
    pos = [(t[k] == 1).sum() for k in range(len(LAYERS))]
    valid = [(t[k] != IGNORE).sum() for k in range(len(LAYERS))]
    flat = np.bincount(flat_classes(t).ravel(), minlength=256)[: len(FLAT_CLASSES)]
    return np.array([*pos, *valid, *flat], dtype=np.int64)


def frequency_table(paths: list, workers: int = 8, lo: float = 0.1, hi: float = 10.0):
    """Label frequencies over `paths` and median-frequency weights clipped to [lo, hi].

    A layer's frequency is its share of positives among its labelled pixels; a flat class's
    frequency is its share of the labelled flat pixels. Weight = median frequency / frequency.
    """
    with ProcessPoolExecutor(workers) as pool:
        total = sum(pool.map(_tile_frequencies, [str(p) for p in paths], chunksize=8))
    n = len(LAYERS)
    pos, valid, flat = total[:n], total[n : 2 * n], total[2 * n :]
    rows = []
    f_layer = pos / np.maximum(valid, 1)
    f_flat = flat / max(flat.sum(), 1)
    for kind, names, f, num, den in (
        ("layer", LAYERS, f_layer, pos, valid),
        ("flat", FLAT_CLASSES, f_flat, flat, np.full(len(flat), flat.sum())),
    ):
        w = np.clip(np.median(f) / np.maximum(f, 1e-12), lo, hi)
        for name, fi, a, b, wi in zip(names, f, num, den, w, strict=True):
            rows.append(
                {
                    "kind": kind,
                    "name": name,
                    "pixels": int(a),
                    "labelled": int(b),
                    "frequency": float(fi),
                    "weight": float(wi),
                }
            )
    return pd.DataFrame(rows)


def _components(m: np.ndarray, radius: int) -> tuple[np.ndarray, np.ndarray]:
    if radius:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, k) > 0
    lab, n = ndimage.label(m, structure=np.ones((3, 3)))
    keep = np.bincount(lab.ravel(), minlength=n + 1) >= MIN_INSTANCE_PX
    keep[0] = False
    return np.where(keep[lab], lab, 0), keep


def instance_counts(pred: np.ndarray, gt: np.ndarray, valid: np.ndarray, radius: int) -> dict:
    """True positive, false positive, and false negative instances of one layer."""
    gl, gkeep = _components(gt, radius)
    pl, pkeep = _components(pred, radius)
    if (~valid).any() and pkeep.any():
        total = np.bincount(pl.ravel(), minlength=len(pkeep))
        unlabelled = np.bincount(pl[~valid].ravel(), minlength=len(pkeep))
        pkeep &= unlabelled < 0.5 * np.maximum(total, 1)
        pl = np.where(pkeep[pl], pl, 0)
    n_g, n_p = int(gkeep.sum()), int(pkeep.sum())
    tp = 0
    if n_g and n_p:
        both = (gl > 0) & (pl > 0)
        pairs, inter = np.unique(np.stack([gl[both], pl[both]]), axis=1, return_counts=True)
        g_size = np.bincount(gl.ravel(), minlength=gl.max() + 1)
        p_size = np.bincount(pl.ravel(), minlength=pl.max() + 1)
        iou = inter / (g_size[pairs[0]] + p_size[pairs[1]] - inter)
        used_g, used_p = set(), set()
        for j in np.argsort(-iou):
            if iou[j] < 0.5:
                break
            a, b = int(pairs[0, j]), int(pairs[1, j])
            if a not in used_g and b not in used_p:
                used_g.add(a)
                used_p.add(b)
                tp += 1
    return {"inst_tp": tp, "inst_fp": n_p - tp, "inst_fn": n_g - tp}


def layer_tile_metrics(task: dict) -> dict:
    """Counts of one tile. `task`: `id`, `mask` (label path), `pred` (bits packed by
    `np.packbits` from a boolean (5, H, W) array), and `shape`."""
    gt = read_label(Path(task["mask"]))
    n = int(np.prod(task["shape"]))
    pred = np.unpackbits(task["pred"], count=n).reshape(task["shape"]).astype(bool)
    pred = pred[:, : gt.shape[1], : gt.shape[2]]
    out = {"id": task["id"]}
    for k, name in enumerate(LAYERS):
        valid = gt[k] != IGNORE
        g, p = gt[k] == 1, pred[k]
        counts = confusion_counts(p, g, valid)
        out |= {f"{name}_{c}": counts[c] for c in ("tp", "fp", "fn")}
        out[f"{name}_valid"] = int(valid.sum())
        if k == 1:
            for tol in LINE_TOLS:
                rc = relaxed_counts(p, g, tol, valid)
                out |= {f"line{tol}_{c}": v for c, v in rc.items()}
        if k in INSTANCE_LAYERS:
            ic = instance_counts(p, g, valid, INSTANCE_LAYERS[k])
            out |= {f"{name}_{c}": v for c, v in ic.items()}
    return out


def layer_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Per-tile scores. IoU is undefined without a positive pixel in the label or prediction.
    Line F1 follows `orx.metrics.tile_scores`; instance F1 is undefined without instances.
    `miou_labeled` averages the layers with labeled positives, so a layer with predicted and no
    labeled positives (IoU 0 in `miou`) does not enter it."""
    out = pd.DataFrame({"id": df["id"]})
    for name in LAYERS:
        denom = (df[f"{name}_tp"] + df[f"{name}_fp"] + df[f"{name}_fn"]).replace(0, np.nan)
        out[f"iou_{name}"] = df[f"{name}_tp"] / denom
    out["miou"] = out[[f"iou_{n}" for n in LAYERS]].mean(axis=1)
    labeled = np.column_stack([(df[f"{n}_tp"] + df[f"{n}_fn"] > 0).to_numpy() for n in LAYERS])
    out["miou_labeled"] = out[[f"iou_{n}" for n in LAYERS]].where(labeled).mean(axis=1)
    for tol in LINE_TOLS:
        n_ref, n_ext = df[f"line{tol}_ref_len"], df[f"line{tol}_ext_len"]
        comp = df[f"line{tol}_ref_matched"] / n_ref.replace(0, np.nan)
        corr = df[f"line{tol}_ext_matched"] / n_ext.replace(0, np.nan)
        out[f"line_f1_{tol}px"] = _f1(comp, corr, n_ref, n_ext)
    for k in INSTANCE_LAYERS:
        name = LAYERS[k]
        tp, fp, fn = (df[f"{name}_inst_{c}"] for c in ("tp", "fp", "fn"))
        out[f"inst_f1_{name}"] = (2 * tp / (2 * tp + fp + fn).replace(0, np.nan)).astype(float)
    return out


def summarize_layers(df: pd.DataFrame) -> dict:
    """Pooled scores: counts summed over tiles, then IoU, F1, line F1, and instance F1."""
    s = df.sum(numeric_only=True)
    out = {"n_tiles": len(df)}
    for name in LAYERS:
        tp, fp, fn = s[f"{name}_tp"], s[f"{name}_fp"], s[f"{name}_fn"]
        n = tp + fp + fn
        out[f"iou_{name}"] = float(tp / n) if n else float("nan")
        out[f"f1_{name}"] = float(2 * tp / (2 * tp + fp + fn)) if n else float("nan")
    ious = [out[f"iou_{n}"] for n in LAYERS]
    out["miou"] = float(np.nanmean(ious)) if np.isfinite(ious).any() else float("nan")
    for tol in LINE_TOLS:
        n_ref, n_ext = s[f"line{tol}_ref_len"], s[f"line{tol}_ext_len"]
        comp = s[f"line{tol}_ref_matched"] / n_ref if n_ref else 0.0
        corr = s[f"line{tol}_ext_matched"] / n_ext if n_ext else 0.0
        f1 = _harmonic(float(comp), float(corr))
        out[f"line_f1_{tol}px"] = f1 if n_ref or n_ext else float("nan")
    for k in INSTANCE_LAYERS:
        name = LAYERS[k]
        tp, fp, fn = (s[f"{name}_inst_{c}"] for c in ("tp", "fp", "fn"))
        denom = 2 * tp + fp + fn
        out[f"inst_f1_{name}"] = float(2 * tp / denom) if denom else float("nan")
    out["miou_tile_mean"] = float(layer_scores(df)["miou"].mean())
    return out
