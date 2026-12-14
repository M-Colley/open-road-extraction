"""`orx labels`: 8-bit images at 0.6 m and road label rasters for every downloaded SpaceNet chip.

Label sets (uint8; 1 road, 0 background, 255 ignore):
- `human_fixed`: SpaceNet centerlines buffered by `labels.half_width_m` (evaluation labels).
- `osm_<snapshot>_fixed`: OSM roads buffered by `labels.half_width_m` (the Meta label).
- `osm_<snapshot>_noise`: class-aware widths plus an ignore band out to `labels.ignore_factor`
  times the half width (M3).
- `labels.human_widths_m`: extra evaluation sets, the SpaceNet centerlines at other widths
  (`human_variants`).
Pixels without image data are 255 in every set.
"""

from __future__ import annotations

import itertools
import logging
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely
from rasterio.features import rasterize

from orx.config import load_data_config
from orx.data.osm import SNAPSHOTS, load_roads
from orx.data.spacenet import raw_dir
from orx.data.tiles import Grid, aoi_crs, chip_grid, chip_index, prepare_image, valid_footprint
from orx.paths import data_dir

log = logging.getLogger(__name__)
IGNORE = 255


def burn(lines, half_widths, grid: Grid, ignore_factor: float = 0.0) -> np.ndarray:
    """Rasterize buffered lines: 1 inside the half width, 255 out to `ignore_factor` times it."""
    out = np.zeros((grid.height, grid.width), np.uint8)
    lines = np.asarray(lines, dtype=object)
    if len(lines) == 0:
        return out
    half = np.broadcast_to(np.asarray(half_widths, float), lines.shape)
    if ignore_factor > 0:
        outer = shapely.buffer(lines, half * ignore_factor)
        rasterize(zip(outer, itertools.repeat(IGNORE)), out=out, transform=grid.transform)
    inner = shapely.buffer(lines, half)
    rasterize(zip(inner, itertools.repeat(1)), out=out, transform=grid.transform)
    return out


def _write_mask(path: Path, mask: np.ndarray, grid: Grid, crs: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    profile = {
        "driver": "GTiff",
        "width": grid.width,
        "height": grid.height,
        "count": 1,
        "dtype": "uint8",
        "crs": crs,
        "transform": grid.transform,
        "compress": "deflate",
        "tiled": True,
        "blockxsize": 256,
        "blockysize": 256,
    }
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(mask, 1)


def human_lines(path: Path, crs: str) -> np.ndarray:
    gdf = gpd.read_file(path)
    if gdf.empty:
        return np.empty(0, dtype=object)
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    geoms = gdf.to_crs(crs).geometry
    return np.asarray(geoms[~(geoms.is_empty | geoms.isna())].values, dtype=object)


def process_chip(task: dict) -> dict:
    """Worker: one chip's image, label sets, and statistics."""
    grid, crs = task["grid"], task["crs"]
    stats = prepare_image(task["src"], task["image"], crs, grid, task["pct"])
    valid = stats.pop("valid")
    sets = dict(task["sets"])
    if task["human"] is not None:
        sets["human_fixed"] = (human_lines(task["human"], crs), task["half_width"], 0.0)
    for name, (lines, half, ignore) in sets.items():
        mask = burn(lines, half, grid, ignore)
        mask[~valid] = IGNORE
        _write_mask(task["labels"] / name / f"{task['id']}.tif", mask, grid, crs)
        n_valid = max(int(valid.sum()), 1)
        stats[f"road_frac_{name}"] = float((mask == 1).sum() / n_valid)
    footprint = valid_footprint(valid, grid.transform, tolerance=grid.transform.a)
    return {
        "id": task["id"],
        "width": grid.width,
        "height": grid.height,
        "valid_frac": float(valid.mean()),
        "footprint": shapely.to_wkb(footprint),
        **stats,
    }


def _expected(root: Path, cid: str, sets: list[str]) -> list[Path]:
    return [root / "images" / f"{cid}.tif"] + [root / "labels" / s / f"{cid}.tif" for s in sets]


def run(aois: list[str] | None = None, workers: int = 8, force: bool = False) -> gpd.GeoDataFrame:
    """Process every downloaded chip of the selected AOIs. Existing outputs are reused."""
    cfg = load_data_config("spacenet")
    root = data_dir() / cfg.root
    table_path = root / "processed.parquet"
    done = gpd.read_parquet(table_path) if table_path.is_file() and not force else None
    lab, gsd = cfg.labels, float(cfg.gsd_m)
    frames = [] if done is None else [done]
    done_ids = set() if done is None else set(done["id"])
    for key in aois or list(cfg.aois):
        index = chip_index(key, zoom=cfg.tile_filter.zoom)
        crs = aoi_crs(index)
        roads = {s: load_roads(key, s, cfg).to_crs(crs) for s in SNAPSHOTS}
        tasks, missing = [], 0
        for row in index.itertuples():
            src = raw_dir() / row.raw_image
            if not (src.is_file() and src.stat().st_size == row.raw_size):
                missing += 1
                continue
            has_human = isinstance(row.raw_label, str)  # NaN for chips without labels
            sets = [s for s in lab.sets if s != "human_fixed" or has_human]
            if row.id in done_ids and all(p.is_file() for p in _expected(root, row.id, sets)):
                continue
            grid = chip_grid(row.geometry.bounds, crs, gsd)
            reach = shapely.box(*grid.bounds).buffer(lab.max_width_m * lab.ignore_factor)
            osm_sets = {}
            for snap, gdf in roads.items():
                sel = gdf.iloc[gdf.sindex.query(reach, predicate="intersects")]
                lines = np.asarray(sel.geometry.values, dtype=object)
                osm_sets[f"osm_{snap}_fixed"] = (lines, lab.half_width_m, 0.0)
                osm_sets[f"osm_{snap}_noise"] = (
                    lines,
                    sel["width_m"].to_numpy() / 2,
                    lab.ignore_factor,
                )
            tasks.append(
                {
                    "id": row.id,
                    "src": src,
                    "image": root / "images" / f"{row.id}.tif",
                    "labels": root / "labels",
                    "crs": crs,
                    "grid": grid,
                    "pct": tuple(cfg.stretch_percentiles),
                    "half_width": lab.half_width_m,
                    "human": raw_dir() / row.raw_label if has_human else None,
                    "sets": {k: v for k, v in osm_sets.items() if k in sets},
                }
            )
        log.info("%s: %d chips to process, %d not downloaded yet", key, len(tasks), missing)
        if not tasks:
            continue
        results = []
        with ProcessPoolExecutor(workers) as pool:
            futures = [pool.submit(process_chip, t) for t in tasks]
            for i, fut in enumerate(as_completed(futures), 1):
                results.append(fut.result())
                if i % 200 == 0:
                    log.info("%s: %d of %d chips", key, i, len(tasks))
        new = pd.DataFrame(results)
        new.insert(1, "aoi", key)
        new.insert(2, "crs", crs)
        footprints = gpd.GeoSeries(shapely.from_wkb(new.pop("footprint")), crs=crs).to_crs(
            "EPSG:4326"
        )
        new = gpd.GeoDataFrame(new, geometry=footprints.values, crs="EPSG:4326")
        if frames:
            frames = [f[~f["id"].isin(new["id"])] for f in frames]
        frames.append(new)
        table = pd.concat(frames, ignore_index=True).sort_values("id", ignore_index=True)
        table = gpd.GeoDataFrame(table, geometry="geometry", crs="EPSG:4326")
        table.to_parquet(table_path)
        frames = [table]
    if not frames:
        raise RuntimeError("no chips processed; download imagery with `orx data spacenet` first")
    n = human_variants(aois, workers, force)
    if n:
        log.info("wrote %d rasters of the extra human label sets", n)
    return frames[0]


def _widen(task: dict) -> int:
    """Worker: the extra human label sets of one chip on the grid of its `human_fixed` raster."""
    with rasterio.open(task["base"]) as src:
        ignore = src.read(1) == IGNORE
        grid = Grid(transform=src.transform, width=src.width, height=src.height)
    lines = human_lines(task["human"], task["crs"])
    for path, width in task["todo"]:
        mask = burn(lines, width / 2, grid)
        mask[ignore] = IGNORE
        _write_mask(path, mask, grid, task["crs"])
    return len(task["todo"])


def human_variants(aois: list[str] | None = None, workers: int = 8, force: bool = False) -> int:
    """Write the sets of `labels.human_widths_m` ({set: road width in m}) for every chip with a
    `human_fixed` raster.

    Each set buffers the SpaceNet centerlines to its width and takes the grid and the ignore
    pixels of `human_fixed`. Existing rasters are kept unless `force`. Returns the number of
    rasters written.
    """
    cfg = load_data_config("spacenet")
    widths = dict(cfg.labels.get("human_widths_m") or {})
    root = data_dir() / cfg.root
    if not widths or not (root / "processed.parquet").is_file():
        return 0
    table = pd.read_parquet(root / "processed.parquet", columns=["id", "aoi", "crs"])
    tasks = []
    for aoi, chips in table.groupby("aoi", sort=True):
        if aois and aoi not in aois:
            continue
        raw = chip_index(aoi, zoom=cfg.tile_filter.zoom).set_index("id")["raw_label"]
        for cid, crs in zip(chips["id"], chips["crs"], strict=True):
            base = root / "labels" / "human_fixed" / f"{cid}.tif"
            todo = [
                (root / "labels" / name / f"{cid}.tif", float(width))
                for name, width in widths.items()
                if force or not (root / "labels" / name / f"{cid}.tif").is_file()
            ]
            label = raw.get(cid)
            if todo and isinstance(label, str) and base.is_file():
                tasks.append({"base": base, "human": raw_dir() / label, "crs": crs, "todo": todo})
    log.info("extra human label sets %s: %d chips to write", sorted(widths), len(tasks))
    if not tasks:
        return 0
    with ProcessPoolExecutor(workers) as pool:
        return sum(pool.map(_widen, tasks, chunksize=16))


def centerlines(force: bool = False) -> pd.DataFrame:
    """SpaceNet centerlines of every chip with human labels, clipped to its valid imagery.

    APLS takes its ground truth graph from these lines. The table is cached as
    `centerlines.parquet` in the Track A root. Columns: `id`, `crs`, and `wkb`, a 2D
    MultiLineString in the chip's projected CRS that is empty when the chip has no roads.
    """
    cfg = load_data_config("spacenet")
    root = data_dir() / cfg.root
    path = root / "centerlines.parquet"
    if path.is_file() and not force:
        return pd.read_parquet(path)
    table = gpd.read_parquet(root / "processed.parquet")
    rows = []
    for aoi, chips in table.groupby("aoi", sort=True):
        crs = chips["crs"].iloc[0]
        labels = chip_index(aoi, zoom=cfg.tile_filter.zoom).set_index("id")["raw_label"]
        footprints = gpd.GeoSeries(chips.geometry.values, crs=table.crs).to_crs(crs)
        for cid, footprint in zip(chips["id"], footprints, strict=True):
            label = labels.get(cid)
            if not isinstance(label, str):  # NaN for chips without labels
                continue
            lines = shapely.force_2d(human_lines(raw_dir() / label, crs))
            parts = shapely.get_parts(shapely.get_parts(shapely.intersection(lines, footprint)))
            keep = (shapely.get_type_id(parts) == 1) & (shapely.length(parts) > 0)
            wkb = shapely.to_wkb(shapely.MultiLineString(list(parts[keep])))
            rows.append({"id": cid, "crs": crs, "wkb": wkb})
    out = pd.DataFrame(rows).sort_values("id", ignore_index=True)
    out.to_parquet(path, index=False)
    log.info("centerlines: %d chips", len(out))
    return out
