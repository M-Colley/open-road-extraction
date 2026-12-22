"""Human labels with one type of OSM error each (E-A10, `docs/preregistration.md`).

The SpaceNet centerlines and the current OSM roads are cut into pieces of at most `step_m`. A piece
is shared when the other source has a piece within `window_m` whose direction differs by at most
`max_angle_deg`. Unshared human pieces are roads that OSM misses, and unshared OSM pieces are roads
that only OSM has. Two label sets recombine the pieces, with the grid, the line width, and the
ignore pixels of `human_fixed`:
- `human_offset`: the shared roads at the OSM position, and the roads that OSM misses. It differs
  from `human_fixed` in the position of the shared roads.
- `human_missing_extra`: the shared roads at the human position, and the roads that only OSM has. It
  differs from `human_fixed` in the set of roads.
`orx ablate --matrix e_a10 --stage labels` writes both for the training chips of the matrix. All
pieces of one source must redraw its own label set (`SOURCES`), so the table of the stage counts the
road pixels that differ.
"""

from __future__ import annotations

import logging
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import shapely
from omegaconf import DictConfig

from orx.data.labels import IGNORE, _write_mask, burn, centerlines
from orx.data.osm import load_roads
from orx.data.splits import track_a_manifest
from orx.data.tiles import Grid
from orx.paths import data_dir, results_dir

log = logging.getLogger(__name__)
SETS = {
    "human_offset": ("osm_shared", "human_only"),
    "human_missing_extra": ("human_shared", "osm_only"),
}
SOURCES = {
    "human_fixed": ("human_shared", "human_only"),
    "osm_now_fixed": ("osm_shared", "osm_only"),
}


def pieces(lines, step: float) -> np.ndarray:
    """The segments of `lines`, cut to at most `step`, as LineStrings of two points."""
    parts = shapely.get_parts(np.asarray(lines, dtype=object))
    parts = shapely.segmentize(parts[shapely.length(parts) > 0], step)
    xy, owner = shapely.get_coordinates(parts, return_index=True)
    i = np.flatnonzero((owner[1:] == owner[:-1]) & (xy[1:] != xy[:-1]).any(axis=1))
    return shapely.linestrings(np.stack([xy[i], xy[i + 1]], axis=1))


def _ends(p: np.ndarray) -> np.ndarray:
    return shapely.get_coordinates(p).reshape(-1, 2, 2)


def shared(a: np.ndarray, b: np.ndarray, window: float, max_angle: float) -> np.ndarray:
    """Whether each piece of `a` has a piece of `b` within `window` that runs in its direction, up
    to `max_angle` degrees. The direction rule keeps a side street apart from the road it joins."""
    out = np.zeros(len(a), dtype=bool)
    if len(a) and len(b):
        ia, ib = shapely.STRtree(b).query(a, predicate="dwithin", distance=window)
        va, vb = (np.diff(_ends(p), axis=1)[:, 0] for p in (a, b))
        turn = np.arctan2(va[ia, 1], va[ia, 0]) - np.arctan2(vb[ib, 1], vb[ib, 0])
        turn = np.abs((turn + np.pi / 2) % np.pi - np.pi / 2)  # a line has no orientation
        out[ia[turn <= np.deg2rad(max_angle)]] = True
    return out


def groups(human, osm, near, lc: DictConfig) -> dict[str, np.ndarray]:
    """The pieces of the human and the OSM lines of a chip, shared or in one source only.

    `near` holds the human lines of the chip and of its neighbors, so an OSM road at the edge of
    the chip finds a human line on the other side of the edge.
    """
    h, o, n = (pieces(x, lc.step_m) for x in (human, osm, near))
    in_osm = shared(h, o, lc.window_m, lc.max_angle_deg)
    in_human = shared(o, n, lc.window_m, lc.max_angle_deg)
    return {
        "human_shared": h[in_osm],
        "human_only": h[~in_osm],
        "osm_shared": o[in_human],
        "osm_only": o[~in_human],
    }


def length_inside(p: np.ndarray, valid: np.ndarray, grid: Grid) -> float:
    """Total length of the pieces whose midpoint lies on a valid pixel."""
    x, y = _ends(p).mean(axis=1).T
    t = grid.transform
    col, row = np.floor((x - t.c) / t.a).astype(int), np.floor((y - t.f) / t.e).astype(int)
    ok = (row >= 0) & (row < grid.height) & (col >= 0) & (col < grid.width)
    ok[ok] = valid[row[ok], col[ok]]
    return float(shapely.length(p)[ok].sum())


def draw(p: np.ndarray, half_width: float, grid: Grid) -> np.ndarray:
    """Raster of the pieces, joined into long lines first."""
    lines = [shapely.line_merge(shapely.multilinestrings(p))] if len(p) else []
    return burn(lines, half_width, grid)


def _read(path: Path) -> tuple[np.ndarray, Grid, str]:
    with rasterio.open(path) as src:
        return src.read(1), Grid(src.transform, src.width, src.height), src.crs


def process_chip(task: dict) -> dict:
    """Worker: both label rasters of a chip, and its table row. The row holds the length per group
    of pieces, the road pixels of all four sets, and the pixels where the pieces of a source and
    its label set disagree (`differs_px_<set>`)."""
    path = f"{task['id']}.tif"
    base, grid, crs = _read(task["labels"] / "human_fixed" / path)
    valid = base != IGNORE
    g = groups(task["human"], task["osm"], task["near"], task["settings"])
    row = {"id": task["id"], "aoi": task["aoi"], "valid_px": int(valid.sum())}
    row |= {f"{name}_m": length_inside(p, valid, grid) for name, p in g.items()}
    masks = {
        name: draw(np.concatenate([g[k] for k in keys]), task["half_width"], grid)
        for name, keys in (SOURCES | SETS).items()
    }
    for name in SOURCES:
        road = _read(task["labels"] / name / path)[0] == 1
        row[f"road_px_{name}"] = int(road.sum())
        row[f"differs_px_{name}"] = int(((masks[name] == 1) != road)[valid].sum())
    for name in SETS:
        masks[name][~valid] = IGNORE
        _write_mask(task["labels"] / name / path, masks[name], grid, crs)
        row[f"road_px_{name}"] = int((masks[name] == 1).sum())
    return row


def run(m: DictConfig, force: bool = False, workers: int = 4) -> pd.DataFrame:
    """The `labels` stage: write both sets for the training chips of the experiments of `m`, and
    one row per chip to `results/<name>/labels.csv`. The stage keeps complete outputs unless
    `force`."""
    from orx.ablate import runs
    from orx.config import load_config

    cfgs = [load_config(exp).data for exp in dict.fromkeys(exp for exp, _ in runs(m))]
    manifest = pd.concat([track_a_manifest(d) for d in cfgs])
    train = manifest[manifest["split"] == "train"].drop_duplicates("id")
    root, out = data_dir() / cfgs[0].root, results_dir() / m.name / "labels.csv"
    files = (root / "labels" / s / f"{cid}.tif" for s in SETS for cid in train["id"])
    if not force and out.is_file() and all(f.is_file() for f in files):
        log.info("skip: %s and the rasters of %d chips exist", out, len(train))
        return pd.read_csv(out)
    half = float(cfgs[0].labels.half_width_m)
    aois = pd.read_csv(results_dir() / "data" / "chips.csv", usecols=["id", "aoi"])
    table = centerlines().merge(aois, on="id")
    rows = []
    for aoi, chips in train.groupby("aoi", sort=True):
        own = table[table["aoi"] == aoi].set_index("id")
        crs = own["crs"].iloc[0]
        near = shapely.get_parts(shapely.from_wkb(own["wkb"].to_numpy()))
        tree = shapely.STRtree(near)
        roads = load_roads(aoi, "now", cfgs[0]).to_crs(crs)
        tasks = []
        for cid in chips["id"]:
            with rasterio.open(root / "labels" / "human_fixed" / f"{cid}.tif") as src:
                reach = shapely.box(*src.bounds).buffer(
                    m.labels.window_m + half, join_style="mitre"
                )
            osm = roads.geometry.iloc[roads.sindex.query(reach, predicate="intersects")]
            tasks.append(
                {
                    "id": cid,
                    "aoi": aoi,
                    "labels": root / "labels",
                    "half_width": half,
                    "settings": m.labels,
                    "human": [shapely.from_wkb(own.at[cid, "wkb"])],
                    "near": near[tree.query(reach, predicate="intersects")],
                    "osm": shapely.clip_by_rect(osm.to_numpy(), *reach.bounds),
                }
            )
        with ProcessPoolExecutor(workers) as pool:
            rows += pool.map(process_chip, tasks, chunksize=16)
        log.info("%s: label sets %s for %d chips", aoi, ", ".join(SETS), len(tasks))
    df = pd.DataFrame(rows).sort_values("id", ignore_index=True)
    for name in SOURCES:
        share = df[f"differs_px_{name}"].sum() / max(df[f"road_px_{name}"].sum(), 1)
        log.info("the pieces redraw %s, except %.3f%% of its road pixels", name, 100 * share)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, lineterminator="\n", float_format="%.6g")
    return df
