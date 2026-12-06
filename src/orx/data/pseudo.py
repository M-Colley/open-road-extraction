"""M5 self-training targets (docs/preregistration.md, Phase 3).

A teacher run predicts every training chip with its own inference. The new target starts from the
OSM label of the student run. Teacher pixels above tau_high that lie more than `min_dist_m` from
an OSM road pixel form candidate components. Each component whose skeleton is at least
`min_len_m` long adds its skeleton as a road at the label half width. With noise-aware labels
(M3), an added road also gets the ignore band. Pixels above tau_low that are not road in the new
target are ignored. tau_high is the candidate with the highest pooled relaxed F1 between the new
targets of the validation chips and their human labels.

The targets of a teacher and seed are written once to `labels/pseudo_<teacher>_seed<k>/` with
`pseudo.json`, which records the settings, the tau_high table, and the chosen value.
"""

from __future__ import annotations

import json
import logging
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from omegaconf import DictConfig
from scipy import ndimage

from orx.metrics import relaxed_counts

log = logging.getLogger(__name__)
IGNORE = 255


def new_target(
    prob: np.ndarray,
    base: np.ndarray,
    valid: np.ndarray,
    tau_high: float,
    tau_low: float,
    gsd: float,
    half_width_m: float,
    ignore_factor: float,
    min_dist_m: float,
    min_len_m: float,
) -> np.ndarray:
    """The M5 target of one chip.

    `prob` is the teacher probability in [0, 1], `base` the OSM label (0, 1, 255), and `valid` the
    mask of pixels with imagery.
    """
    from skan import Skeleton, summarize
    from skimage.morphology import skeletonize

    out = base.copy()
    road = base == 1
    if road.any():
        far = ndimage.distance_transform_edt(~road) * gsd > min_dist_m
    else:
        far = np.ones_like(road)
    skel = skeletonize((prob > tau_high) & far & valid)
    comp, n = ndimage.label(skel, structure=np.ones((3, 3)))
    # Isolated pixels have no length, and skan fails on a skeleton without edges.
    sizes = np.bincount(comp.ravel(), minlength=n + 1)
    sizes[0] = 0
    skel = (sizes > 1)[comp]
    if skel.any():
        branches = summarize(Skeleton(skel, spacing=gsd), separator="_")
        ids = comp[
            branches["image_coord_src_0"].to_numpy(int), branches["image_coord_src_1"].to_numpy(int)
        ]
        lengths = pd.Series(branches["branch_distance"].to_numpy()).groupby(ids).sum()
        keep = lengths.index[lengths >= min_len_m].to_numpy()
        if keep.size:
            dist = ndimage.distance_transform_edt(~np.isin(comp, keep)) * gsd
            added = (dist <= half_width_m) & valid
            if ignore_factor > 0:
                band = (dist <= ignore_factor * half_width_m) & valid & ~added & (out != 1)
                out[band] = IGNORE
            out[added] = 1
    out[(prob > tau_low) & (out != 1)] = IGNORE
    return out


def _read(path: Path) -> tuple[np.ndarray, dict]:
    with rasterio.open(path) as src:
        return src.read(1), src.profile


def _val_task(task: dict) -> list[dict]:
    """Worker: relaxed counts of the new targets of one validation chip for every tau_high."""
    base, _ = _read(task["base"])
    valid = _read(task["fixed"])[0] != IGNORE
    human, _ = _read(task["human"])
    prob = task["prob"] / 255.0
    rows = []
    for tau in task["taus"]:
        new = new_target(prob, base, valid, tau_high=tau, **task["params"])
        counts = relaxed_counts(new == 1, human == 1, task["tol_px"], human != IGNORE)
        rows.append({"id": task["id"], "tau_high": tau, **counts})
    return rows


def _train_task(task: dict) -> None:
    """Worker: write the new target of one training chip."""
    base, profile = _read(task["base"])
    valid = _read(task["fixed"])[0] != IGNORE
    new = new_target(task["prob"] / 255.0, base, valid, tau_high=task["tau"], **task["params"])
    tmp = task["out"].with_name(task["out"].name + ".tmp")
    with rasterio.open(tmp, "w", **(profile | {"driver": "GTiff"})) as dst:
        dst.write(new, 1)
    tmp.replace(task["out"])


def _pool_map(fn, tasks: list, workers: int) -> list:
    if workers > 1 and len(tasks) >= 16:
        with ProcessPoolExecutor(workers) as pool:
            return list(pool.map(fn, tasks, chunksize=4))
    return [fn(t) for t in tasks]


def pseudo_labels(cfg: DictConfig, seed: int, workers: int | None = None) -> str:
    """Build or reuse the M5 targets of student config `cfg` for `seed`. Returns the label set.

    The teacher is the run `cfg.pseudo.teacher` with the same seed. Its validation and training
    probabilities come from `orx.evaluate.cached_probs` with the teacher's own inference.
    """
    import torch

    from orx.config import data_root, load_config
    from orx.data.dataset import split_dataset
    from orx.envinfo import free_cuda_memory
    from orx.evaluate import cached_probs, settings, target_config
    from orx.train import run_dir

    p = cfg.pseudo
    teacher = load_config(p.teacher)
    trun = run_dir(teacher, seed)
    if not (trun / "done.json").is_file():
        raise RuntimeError(f"teacher run {trun} has not finished training")
    base_set = str(cfg.data.label_train)
    if not base_set.startswith("osm_"):
        raise ValueError(f"M5 starts from an OSM label set, not {base_set}")
    lab = cfg.data.labels
    params = {
        "tau_low": float(p.tau_low),
        "gsd": float(cfg.data.gsd_m),
        "half_width_m": float(lab.half_width_m),
        "ignore_factor": float(lab.ignore_factor) if base_set.endswith("_noise") else 0.0,
        "min_dist_m": float(p.min_dist_m),
        "min_len_m": float(p.min_len_m),
    }
    name = f"pseudo_{p.teacher}_seed{seed}"
    root = data_root(cfg)
    out_dir = root / "labels" / name
    meta = {
        "teacher": str(p.teacher),
        "seed": seed,
        "teacher_config_hash": json.loads((trun / "run.json").read_text())["config_hash"],
        "base": base_set,
        "params": params,
        "tau_candidates": [float(t) for t in p.tau_high],
    }
    train_rows = split_dataset(cfg, "train", train=False).rows
    outs = [out_dir / f"{i}.tif" for i in train_rows["id"]]
    meta_path = out_dir / "pseudo.json"
    if meta_path.is_file():
        old = json.loads(meta_path.read_text())
        if {k: old.get(k) for k in meta} != meta:
            raise RuntimeError(f"{out_dir} holds targets of other settings. Delete it to rebuild.")
        if all(o.is_file() for o in outs):
            return name

    workers = workers or min(8, os.cpu_count() or 1)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    s = settings(teacher)
    val_cfg, val_split = target_config(teacher, "val")
    val_probs = cached_probs(trun, "val_best", val_cfg, val_split, "best", s, False, dev)
    train_probs = cached_probs(trun, "train_best", teacher, "train", "best", s, False, dev)
    free_cuda_memory()

    def label(kind: str, cid: str) -> Path:
        return root / "labels" / kind / f"{cid}.tif"

    val_rows = split_dataset(cfg, "val", train=False).rows
    tol_px = float(cfg.eval.relaxed_tol_m) / params["gsd"]
    tasks = [
        {
            "id": cid,
            "prob": val_probs[cid],
            "base": label(base_set, cid),
            "fixed": label("osm_now_fixed", cid),
            "human": root / mask,
            "taus": meta["tau_candidates"],
            "tol_px": tol_px,
            "params": params,
        }
        for cid, mask in zip(val_rows["id"], val_rows["mask"], strict=True)
    ]
    counts = pd.DataFrame([r for rows in _pool_map(_val_task, tasks, workers) for r in rows])
    table = counts.groupby("tau_high")[["ref_len", "ref_matched", "ext_len", "ext_matched"]].sum()
    table["completeness"] = table.ref_matched / table.ref_len
    table["correctness"] = table.ext_matched / table.ext_len
    table["relaxed_f1"] = (
        2 * table.completeness * table.correctness / (table.completeness + table.correctness)
    )
    tau = float(table["relaxed_f1"].idxmax())  # the first maximum: the lowest tied value
    log.info("M5 %s: tau_high %.2f\n%s", name, tau, table.round(4).to_string())

    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = [
        {
            "prob": train_probs[cid],
            "base": label(base_set, cid),
            "fixed": label("osm_now_fixed", cid),
            "out": out,
            "tau": tau,
            "params": params,
        }
        for cid, out in zip(train_rows["id"], outs, strict=True)
    ]
    _pool_map(_train_task, tasks, workers)
    meta |= {"tau_high": tau, "val_table": table.reset_index().to_dict(orient="records")}
    meta_path.write_text(json.dumps(meta, indent=2))
    return name
