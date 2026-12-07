"""`orx vectorize`: the road graphs of a run's predictions as a GeoPackage (plan Section 6.2).

The graph of a chip is the skeleton graph of the thresholded prediction on valid pixels, the
proposal graph of APLS (`orx.metrics.tile_metrics`). With `m7`, the M7 post-processing runs with
the thresholds that `orx.evaluate.tune_graph` chose on validation. The GeoPackage holds the
layers `edges_<aoi>` and `nodes_<aoi>` in the projected CRS of each AOI. Edges carry the chip id,
their end nodes, and their length in metres. Nodes carry the chip id and their degree. A sidecar
JSON file records the settings, so an unchanged graph is not computed again.
"""

from __future__ import annotations

import json
import logging
import warnings
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely
from omegaconf import DictConfig
from rasterio.errors import NotGeoreferencedWarning

from orx.paths import runs_dir

log = logging.getLogger(__name__)


def m7_params(cfg: DictConfig, ckpt: str = "best", target: str = "val") -> dict:
    """The M7 thresholds that `orx ablate --stage m7` tuned for the experiment of `cfg`."""
    from orx.evaluate import settings

    path = runs_dir() / cfg.name / f"m7_{target}_{ckpt}.json"
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing; run the m7 stage of `orx ablate` first")
    tuned = json.loads(path.read_text())
    if tuned["key"]["settings"] != settings(cfg):
        raise ValueError(f"{path} was tuned with other evaluation settings")
    return tuned["params"]


def chip_graph(task: dict) -> dict:
    """Worker: the edges and nodes of one chip's road graph, with WKB edge geometries.

    `task` holds `id`, `prob` (uint8, 255 is 1), `mask` (label raster path), `threshold`,
    `ignore`, and optional `postprocess` keyword arguments of `orx.graph.postprocess`.
    """
    from orx.graph import mask_to_graph, postprocess

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        with rasterio.open(task["mask"]) as src:
            mask, transform, crs = src.read(1), src.transform, src.crs
    prob = task["prob"]
    g = mask_to_graph((prob > task["threshold"] * 255) & (mask != task["ignore"]), transform)
    if task.get("postprocess"):
        g = postprocess(g, prob / 255.0, transform, **task["postprocess"])
    edges = [(int(u), int(v), d["geometry"].wkb, d["length"]) for u, v, d in g.edges(data=True)]
    return {
        "id": task["id"],
        "crs": crs.to_string() if crs else None,
        "edges": edges,
        "nodes": [(int(n), d["x"], d["y"], int(g.degree(n))) for n, d in g.nodes(data=True)],
    }


def _layers(graphs: list[dict], aois: pd.Series) -> dict[str, gpd.GeoDataFrame]:
    """The edge and node layers of every AOI."""
    out = {}
    for aoi in sorted(set(aois)):
        chips = [g for g in graphs if aois[g["id"]] == aoi]
        crs = next((g["crs"] for g in chips if g["crs"]), None)
        e = [(g["id"], u, v, w, n) for g in chips for u, v, w, n in g["edges"]]
        n = [(g["id"], k, x, y, d) for g in chips for k, x, y, d in g["nodes"]]
        out[f"edges_{aoi}"] = gpd.GeoDataFrame(
            {
                "chip": [r[0] for r in e],
                "u": np.array([r[1] for r in e], dtype=np.int64),
                "v": np.array([r[2] for r in e], dtype=np.int64),
                "length_m": np.array([r[4] for r in e], dtype=float),
            },
            geometry=shapely.from_wkb([r[3] for r in e]) if e else [],
            crs=crs,
        )
        out[f"nodes_{aoi}"] = gpd.GeoDataFrame(
            {
                "chip": [r[0] for r in n],
                "node": np.array([r[1] for r in n], dtype=np.int64),
                "degree": np.array([r[4] for r in n], dtype=np.int64),
            },
            geometry=shapely.points([(r[2], r[3]) for r in n]) if n else [],
            crs=crs,
        )
    return out


def vectorize(
    cfg: DictConfig,
    seed: int,
    target: str = "test",
    ckpt: str = "best",
    m7: bool = False,
    force: bool = False,
    device: str | None = None,
    workers: int | None = None,
) -> Path:
    """Write `graph_<target>_<ckpt>[_m7].gpkg` in the run directory and return its path.

    The graphs come from the cached probabilities of `orx eval`. A missing cache is predicted
    on `device`.
    """
    import torch

    from orx.data.dataset import split_dataset
    from orx.evaluate import _map, cached_probs, settings, target_config, tile_tasks
    from orx.train import run_dir

    run = run_dir(cfg, seed)
    stem = f"{target}_{ckpt}" + ("_m7" if m7 else "")
    path, meta = run / f"graph_{stem}.gpkg", run / f"graph_{stem}.json"
    s = settings(cfg)
    key = {"settings": s, "postprocess": m7_params(cfg, ckpt) if m7 else None}
    if path.is_file() and meta.is_file() and not force and json.loads(meta.read_text()) == key:
        log.info("skip: %s exists", path)
        return path
    data_cfg, split = target_config(cfg, target)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    probs = cached_probs(run, f"{target}_{ckpt}", data_cfg, split, ckpt, s, False, dev)
    tasks = tile_tasks(data_cfg, split, probs, s, apls=False)
    for t in tasks:
        t["postprocess"] = key["postprocess"]
    graphs = _map(chip_graph, tasks, workers)
    rows = split_dataset(data_cfg, split, train=False).rows
    aois = rows.set_index(rows["id"].astype(str))["aoi"] if "aoi" in rows else None
    if aois is None:
        aois = pd.Series("all", index=[g["id"] for g in graphs])
    tmp = path.with_name(path.stem + ".tmp.gpkg")
    tmp.unlink(missing_ok=True)
    for name, layer in _layers(graphs, aois).items():
        layer.to_file(tmp, layer=name, driver="GPKG")
    tmp.replace(path)
    meta.write_text(json.dumps(key, indent=2))
    n_edges = sum(len(g["edges"]) for g in graphs)
    km = sum(e[3] for g in graphs for e in g["edges"]) / 1000
    log.info("%s: %d chips, %d edges, %.1f km", path, len(graphs), n_edges, km)
    return path


def read_edges(path: Path) -> pd.DataFrame:
    """The edges of every layer `edges_<aoi>` of a graph GeoPackage: `aoi`, `chip`, WKB `wkb`."""
    import pyogrio

    frames = []
    for name, _ in pyogrio.list_layers(path):
        if name.startswith("edges_"):
            gdf = gpd.read_file(path, layer=name)
            aoi = name.removeprefix("edges_")
            wkb = gdf.geometry.to_wkb()
            frames.append(pd.DataFrame({"aoi": aoi, "chip": gdf["chip"], "wkb": wkb}))
    return pd.concat(frames, ignore_index=True)
