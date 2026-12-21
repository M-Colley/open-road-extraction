"""Evaluation of a trained run: per-tile metrics (CSV) and a pooled summary (JSON).

Inference runs once per evaluation set and checkpoint. The road probability of every tile is
cached as an 8-bit map in `probs_<set>_<ckpt>.npz`. The default inference is one pass on the full
tile, padded to a multiple of 32. `eval.sliding_window` ({roi, overlap}) switches to MONAI's
sliding window with Gaussian weights, and `eval.tta` averages the eight flips and right-angle
rotations of the input (D4). Metrics come from the cached maps: pixel, relaxed, and clDice
counts per tile, and APLS per tile when `eval.graph.apls` is set. APLS compares the skeleton
graph of the prediction with the SpaceNet centerlines (`orx.data.labels.centerlines`), after
`orx.graph.postprocess` when `eval.graph.postprocess` holds its settings.

A run is evaluated on a split of its own data, or on a target from `eval.targets`. A target
names a data config, a split, optional `data.*` overrides, and an optional batch size. Outputs
are cached in the run directory as `eval_<split or target>_<ckpt>`, with `_<tag>` appended when
a tag is given (for example `m7`). Each output stores the settings that produced it, and a change
of settings recomputes it.

`tune_threshold` picks the threshold of a run with the highest pooled IoU on its validation tiles.
The histograms of the 8-bit probabilities on road and background pixels give the IoU at every
threshold in one pass.

`tune_graph` is M7. It picks the post-processing thresholds of `GRAPH_GRID` with the highest
mean validation APLS over the seeds of a configuration.
"""

from __future__ import annotations

import copy
import json
import logging
import os
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from functools import cache, partial
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

from orx.config import data_root, load_data_config
from orx.data.dataset import pad_collate, split_dataset
from orx.metrics import iou_curve, summarize, tile_histogram, tile_metrics
from orx.paths import runs_dir
from orx.train import RoadSegModule, run_dir

log = logging.getLogger(__name__)
# Settings of the outputs written before evaluations stored their settings.
LEGACY_SETTINGS = {
    "threshold": 0.5,
    "relaxed_tol_m": 2.0,
    "pad_multiple": 32,
    "tta": False,
    "sliding_window": None,
    "graph": None,
}
INFERENCE_KEYS = ("pad_multiple", "tta", "sliding_window")
# M7 grid (docs/preregistration.md): spur length, gap length, and gap angle.
GRAPH_GRID = {
    "spur_m": (5.0, 10.0, 20.0),
    "gap_m": (10.0, 15.0, 25.0),
    "angle_deg": (20.0, 30.0, 45.0),
}
GRAPH_FIXED = {"support": 0.1, "simplify_m": 1.0}
THRESHOLDS = tuple(i / 100 for i in range(1, 100))
SMALL_SET = 1000  # tiles that evaluation reads without loader processes


def settings(cfg: DictConfig) -> dict:
    """The evaluation settings that change the outputs."""

    def plain(x):
        return OmegaConf.to_container(x, resolve=True) if isinstance(x, DictConfig) else x

    e = cfg.eval
    return {
        "threshold": float(e.threshold),
        "relaxed_tol_m": float(e.relaxed_tol_m),
        "pad_multiple": int(e.pad_multiple),
        "tta": bool(e.get("tta") or False),
        "sliding_window": plain(e.get("sliding_window")) or None,
        "graph": plain(e.get("graph")) or None,
    }


def load_module(run: Path, ckpt: str, device: torch.device) -> RoadSegModule:
    cfg = OmegaConf.load(run / "config.yaml")
    cfg.model.weights = None  # the checkpoint holds all weights
    # Load on the CPU: the checkpoint also holds the optimizer state, which the GPU does not need.
    module = RoadSegModule.load_from_checkpoint(
        run / "checkpoints" / f"{ckpt}.ckpt",
        map_location="cpu",
        cfg=OmegaConf.to_container(cfg, resolve=True),
    )
    return module.eval().to(device)


def target_config(cfg: DictConfig, target: str) -> tuple[DictConfig, str]:
    """The run config with the data of `eval.targets[target]`, and the target's split."""
    if target not in cfg.eval.targets:
        raise KeyError(f"{cfg.name} has no eval target {target!r}")
    t = cfg.eval.targets[target]
    out = copy.deepcopy(cfg)
    out.data = load_data_config(t.data, list(t.get("overrides") or []))
    out.eval.batch_size = t.get("batch_size") or cfg.eval.batch_size
    return out, t.split


def d4(predict):
    """Average `predict` over the eight flips and right-angle rotations of an NCHW input."""

    def run(x: torch.Tensor) -> torch.Tensor:
        out = 0.0
        for k in range(4):
            for flip in (False, True):
                t = torch.rot90(x, k, (-2, -1))
                y = predict(t.flip(-1) if flip else t)
                out = out + torch.rot90(y.flip(-1) if flip else y, -k, (-2, -1))
        return out / 8

    return run


def batches(loader: DataLoader) -> Iterator[dict]:
    """The batches of `loader`. Without loader processes, this process reads a tile with one torch
    thread, as a loader process does. With 20 threads and other programs on the CPU, a tile took
    1.9 s in place of 0.03 to 0.1 s, because the threads wait for each other."""
    threads, it = torch.get_num_threads(), iter(loader)
    while True:
        torch.set_num_threads(1)
        try:
            batch = next(it)
        except StopIteration:
            return
        finally:
            torch.set_num_threads(threads)
        yield batch


@torch.inference_mode()
def predict(module: RoadSegModule, loader: DataLoader, dev: torch.device, s: dict) -> dict:
    """Road probability of every tile as uint8 (255 is 1), cropped to the tile size."""
    amp = dev.type == "cuda" and torch.cuda.is_bf16_supported()

    def prob(x: torch.Tensor) -> torch.Tensor:
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
            logits = module(x)
        return torch.sigmoid(logits.float())

    f = d4(prob) if s["tta"] else prob
    sw = s["sliding_window"]
    out = {}
    for batch in batches(loader):
        x = batch["image"].to(dev)
        if sw:
            from monai.inferers import sliding_window_inference

            p = sliding_window_inference(
                x, (sw["roi"], sw["roi"]), len(x), f, overlap=sw["overlap"], mode="gaussian"
            )
        else:
            p = f(x)
        p = (p[:, 0].clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()
        for i, tile_id in enumerate(batch["id"]):
            out[tile_id] = p[i, : int(batch["height"][i]), : int(batch["width"][i])]
    return out


def cached_probs(
    run: Path, stem: str, data_cfg: DictConfig, split: str, ckpt: str, s: dict, force: bool, dev
) -> dict:
    """The probability maps of `split`, from `probs_<stem>.npz` when its settings match."""
    path, meta = run / f"probs_{stem}.npz", run / f"probs_{stem}.json"
    keys = {k: s[k] for k in INFERENCE_KEYS}
    if path.is_file() and meta.is_file() and not force and json.loads(meta.read_text()) == keys:
        with np.load(path) as z:
            return {k: z[k] for k in z.files}
    module = load_module(run, ckpt, dev)
    ds = split_dataset(data_cfg, split, train=False)
    loader = DataLoader(
        ds,
        batch_size=data_cfg.eval.batch_size,
        # Starting a loader process takes longer than reading a small set in this process.
        num_workers=data_cfg.eval.num_workers if len(ds) > SMALL_SET else 0,
        collate_fn=partial(pad_collate, ignore_index=ds.ignore_index),
    )
    probs = predict(module, loader, dev, s)
    np.savez_compressed(path, **probs)
    meta.write_text(json.dumps(keys))
    return probs


def tile_tasks(data_cfg: DictConfig, split: str, probs: dict, s: dict, apls: bool) -> list[dict]:
    """Worker inputs of the tiles of `split`, with the SpaceNet centerlines when `apls` is set."""
    rows = split_dataset(data_cfg, split, train=False).rows
    root = data_root(data_cfg)
    ids = rows["id"].astype(str)
    gt = None
    if apls:
        from orx.data.labels import centerlines

        gt = centerlines().set_index("id")["wkb"]
        missing = sorted(set(ids) - set(gt.index))
        if missing:
            raise KeyError(f"no centerlines for {len(missing)} tiles, e.g. {missing[0]}")
    base = {
        "threshold": s["threshold"],
        "tol_px": s["relaxed_tol_m"] / data_cfg.data.gsd_m,
        "ignore": data_cfg.data.ignore_index,
    }
    return [
        base | {"id": i, "prob": probs[i], "mask": root / m, "gt": None if gt is None else gt[i]}
        for i, m in zip(ids, rows["mask"], strict=True)
    ]


@cache
def _pool(workers: int) -> ProcessPoolExecutor:
    """One pool for all runs of a stage. Windows starts a worker in about 10 s, and in minutes when
    other programs use the CPU."""
    return ProcessPoolExecutor(workers)


def _map(fn, tasks: list, workers: int | None) -> list:
    workers = workers or min(8, os.cpu_count() or 1)
    if workers < 2 or len(tasks) < 16:  # small sets run in this process
        return [fn(t) for t in tasks]
    try:
        return list(_pool(workers).map(fn, tasks, chunksize=4))
    except BrokenProcessPool:  # a worker ended, for example without memory
        _pool.cache_clear()  # the next call starts a new pool
        raise


def evaluate(
    cfg: DictConfig,
    seed: int,
    split: str = "test",
    ckpt: str = "best",
    force: bool = False,
    device: str | None = None,
    target: str | None = None,
    workers: int | None = None,
    tag: str | None = None,
) -> dict:
    """Evaluate on `split` of the run's own data, or on `target` (which sets its own split).

    `workers` processes compute the tile metrics (default: up to 8). `tag` names outputs whose
    settings differ from the plain evaluation. They share its cached probabilities.
    """
    if cfg.get("task"):  # Track B
        from orx.markings import evaluate_layers

        return evaluate_layers(cfg, seed, split, ckpt, force, device, target, workers or 8)
    run = run_dir(cfg, seed)
    stem = f"{target or split}_{ckpt}"
    out_stem = f"{stem}_{tag}" if tag else stem
    out_csv, out_json = run / f"eval_{out_stem}_tiles.csv", run / f"eval_{out_stem}.json"
    s = settings(cfg)
    if out_json.exists() and not force:
        old = json.loads(out_json.read_text())
        if old.get("settings", LEGACY_SETTINGS) == s:
            log.info("skip: %s exists", out_json)
            return old
        log.info("%s has other settings: recomputing", out_json)

    data_cfg = cfg
    if target is not None:
        data_cfg, split = target_config(cfg, target)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    probs = cached_probs(run, stem, data_cfg, split, ckpt, s, force, dev)

    graph = s["graph"] or {}
    tasks = tile_tasks(data_cfg, split, probs, s, apls=bool(graph.get("apls")))
    for t in tasks:
        t["postprocess"] = graph.get("postprocess")
    df = pd.DataFrame(_map(tile_metrics, tasks, workers))
    df.to_csv(out_csv, index=False, lineterminator="\n")
    summary = {
        "name": cfg.name,
        "seed": seed,
        "target": target,
        "split": split,
        "ckpt": ckpt,
        "tag": tag,
        "settings": s,
        **summarize(df),
    }
    out_json.write_text(json.dumps(summary, indent=2))
    return summary


def tune_threshold(
    cfg: DictConfig,
    seed: int,
    split: str = "val",
    ckpt: str = "best",
    force: bool = False,
    device: str | None = None,
    workers: int | None = None,
) -> float:
    """The threshold in `THRESHOLDS` with the highest pooled IoU on `split` of the run's own data.

    Ties go to the lowest threshold. Writes `threshold_<split>_<ckpt>.json` in the run directory
    with the threshold, its IoU, the IoU at `eval.threshold`, and the IoU at every threshold.
    """
    if cfg.get("task"):
        raise ValueError(f"{cfg.name}: only Track A runs have a road threshold")
    run = run_dir(cfg, seed)
    out_json = run / f"threshold_{split}_{ckpt}.json"
    s = settings(cfg)
    key = {k: s[k] for k in INFERENCE_KEYS} | {"thresholds": list(THRESHOLDS)}
    if out_json.is_file() and not force:
        old = json.loads(out_json.read_text())
        if old["key"] == key:
            return old["threshold"]
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    probs = cached_probs(run, f"{split}_{ckpt}", cfg, split, ckpt, s, force, dev)
    tasks = tile_tasks(cfg, split, probs, s, apls=False)
    road, background = np.sum(_map(tile_histogram, tasks, workers), axis=0)
    iou = iou_curve(road, background, THRESHOLDS)
    best = int(np.argmax(iou))
    out = {
        "threshold": THRESHOLDS[best],
        "iou": float(iou[best]),
        "iou_at_default": float(iou_curve(road, background, [s["threshold"]])[0]),
        "n_tiles": len(tasks),
        "curve": [float(x) for x in iou],
        "key": key,
    }
    out_json.write_text(json.dumps(out, indent=2))
    log.info("%s seed %d %s: threshold %.2f", cfg.name, seed, ckpt, out["threshold"])
    return out["threshold"]


def tune_graph(
    cfg: DictConfig,
    seeds,
    target: str = "val",
    ckpt: str = "best",
    force: bool = False,
    device: str | None = None,
    workers: int | None = None,
    grid: dict | None = None,
    name: str = "m7",
) -> dict:
    """M7: the grid point with the highest mean tile APLS on `target`, averaged over seeds.

    The grid is `GRAPH_GRID` unless `grid` gives other values for the same three thresholds.
    Writes `<name>_<target>_<ckpt>.json` (the chosen point and the grid means) and
    `<name>_<target>_<ckpt>_tiles.csv` (APLS per seed, tile, and grid point) in the experiment
    directory. Returns the keyword arguments of `orx.graph.postprocess`.
    """
    from orx.metrics import tile_apls_grid

    axes = {k: tuple(float(x) for x in v) for k, v in (grid or GRAPH_GRID).items()}
    if set(axes) != set(GRAPH_GRID):
        raise ValueError(f"an M7 grid needs exactly the thresholds {sorted(GRAPH_GRID)}")
    axes = {k: axes[k] for k in GRAPH_GRID}
    exp_dir = runs_dir() / cfg.name
    out_json = exp_dir / f"{name}_{target}_{ckpt}.json"
    s = settings(cfg)
    grid = [dict(zip(axes, v, strict=True)) | GRAPH_FIXED for v in product(*axes.values())]
    key = {"seeds": [int(x) for x in seeds], "grid": grid, "settings": s}
    if out_json.is_file() and not force:
        old = json.loads(out_json.read_text())
        if old.get("key") == key:
            return old["params"]
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    data_cfg, split = target_config(cfg, target)
    frames = []
    for seed in key["seeds"]:
        run = run_dir(cfg, seed)
        probs = cached_probs(run, f"{target}_{ckpt}", data_cfg, split, ckpt, s, False, dev)
        tasks = [t | {"grid": grid} for t in tile_tasks(data_cfg, split, probs, s, apls=True)]
        rows = [r for rs in _map(tile_apls_grid, tasks, workers) for r in rs]
        frames.append(pd.DataFrame(rows).assign(seed=seed))
    df = pd.concat(frames, ignore_index=True)
    exp_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(exp_dir / f"{name}_{target}_{ckpt}_tiles.csv", index=False, lineterminator="\n")
    names = list(axes)
    means = df.groupby(["seed", *names])["apls"].mean().groupby(names).mean()
    best = means.idxmax()  # the first maximum in grid order
    params = dict(zip(names, (float(v) for v in best), strict=True)) | GRAPH_FIXED
    out = {
        "key": key,
        "params": params,
        "apls_mean": float(means.max()),
        "grid_means": means.rename("apls_mean").reset_index().to_dict(orient="records"),
    }
    out_json.write_text(json.dumps(out, indent=2))
    return params
