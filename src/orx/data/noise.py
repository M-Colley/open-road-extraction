"""OSM label noise against SpaceNet human centerlines on the training blocks.

Lines are sampled every `noise.step_m` metres inside the valid footprint of the training chips.
- Omission: share of human length farther than `noise.tolerance_m` from OSM.
- Commission: share of OSM length farther than `noise.tolerance_m` from human lines.
- Omission far and commission far: the parts of these shares without any line of the other
  source within `noise.offset_window_m`.
- Lateral offset: median distance from human samples to OSM, over samples within
  `noise.offset_window_m`.
- Shift: median east and north components of the vector from human samples to the nearest OSM
  point, over the same samples. A georegistration error between the imagery and OSM gives a
  shift; placement differences in varying directions give a shift near zero.
- Added and removed: share of current OSM length farther than the tolerance from date-matched OSM,
  and the reverse.

The class table splits commission by the class group of each OSM way. For human samples with an
OSM line within `noise.offset_window_m`, it gives the share between the tolerance and the window by
the class group and by the `oneway` tag of the nearest OSM way.
"""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from omegaconf import DictConfig

from orx.data.osm import SNAPSHOTS, load_roads
from orx.data.spacenet import raw_dir
from orx.data.tiles import aoi_crs, chip_index
from orx.paths import data_dir

CLASS_GROUPS = {
    "motorway": "motorway and trunk",
    "trunk": "motorway and trunk",
    "primary": "primary to tertiary",
    "secondary": "primary to tertiary",
    "tertiary": "primary to tertiary",
    "unclassified": "residential",
    "residential": "residential",
    "living_street": "residential",
    "service": "service",
}
ONEWAY = ("yes", "1", "-1", "true")


def class_group(highway) -> np.ndarray:
    """Class group of each `highway` value; links join their road class."""
    s = pd.Series(np.asarray(highway, dtype=str)).str.removesuffix("_link")
    return s.map(CLASS_GROUPS).fillna("other").to_numpy(dtype=object)


def _pieces(lines: np.ndarray, step: float) -> np.ndarray:
    return np.maximum(np.ceil(shapely.length(lines) / step), 1).astype(int)


def sample_owner(lines: np.ndarray, step: float) -> np.ndarray:
    """Index of the line of each point that `sample_points` returns."""
    lines = np.asarray(lines, dtype=object)
    return (
        np.repeat(np.arange(len(lines)), _pieces(lines, step)) if len(lines) else np.empty(0, int)
    )


def sample_points(lines: np.ndarray, step: float) -> tuple[np.ndarray, np.ndarray]:
    """Points at the centres of equal pieces no longer than `step`, and the piece lengths."""
    lines = np.asarray(lines, dtype=object)
    if len(lines) == 0:
        return np.empty(0, dtype=object), np.empty(0)
    lengths = shapely.length(lines)
    n = _pieces(lines, step)
    owner = np.repeat(np.arange(len(lines)), n)
    k = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
    piece = np.repeat(lengths / n, n)
    return shapely.line_interpolate_point(lines[owner], (k + 0.5) * piece), piece


def nearest_distance(points: np.ndarray, lines: np.ndarray, max_distance: float) -> np.ndarray:
    """Distance from each point to the nearest line; inf beyond `max_distance`."""
    d = np.full(len(points), np.inf)
    if len(points) and len(lines):
        tree = shapely.STRtree(np.asarray(lines, dtype=object))
        (ip, _), dist = tree.query_nearest(points, max_distance=max_distance, return_distance=True)
        np.minimum.at(d, ip, dist)
    return d


def nearest_line(
    points: np.ndarray, lines: np.ndarray, max_distance: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Distance, (x, y) vector, and index of the nearest line per point; inf, NaN, -1 beyond it."""
    d = np.full(len(points), np.inf)
    v = np.full((len(points), 2), np.nan)
    idx = np.full(len(points), -1)
    if len(points) and len(lines):
        lines = np.asarray(lines, dtype=object)
        tree = shapely.STRtree(lines)
        (ip, il), dist = tree.query_nearest(points, max_distance=max_distance, return_distance=True)
        ip, first = np.unique(ip, return_index=True)  # one of several equidistant lines
        il, d[ip] = il[first], dist[first]
        idx[ip] = il
        ends = shapely.get_coordinates(shapely.shortest_line(points[ip], lines[il]))
        v[ip] = ends[1::2] - ends[0::2]
    return d, v, idx


def chip_of(points: np.ndarray, footprints: np.ndarray) -> np.ndarray:
    """Index of the first footprint that holds each point; -1 for points outside all of them."""
    out = np.full(len(points), -1)
    if len(points) and len(footprints):
        tree = shapely.STRtree(np.asarray(footprints, dtype=object))
        ip, ic = tree.query(points, predicate="intersects")
        ip, first = np.unique(ip, return_index=True)
        out[ip] = ic[first]
    return out


def chip_medians(owner: np.ndarray, d: np.ndarray, v: np.ndarray, n_chips: int) -> pd.DataFrame:
    """Matched samples and medians of distance and (x, y) vector per chip, for finite `d`."""
    ok = (owner >= 0) & np.isfinite(d)
    frame = pd.DataFrame({"chip": owner[ok], "d": d[ok], "dx": v[ok, 0], "dy": v[ok, 1]})
    g = frame.groupby("chip")
    out = pd.DataFrame(
        {
            "matched": g.size(),
            "offset_median_m": g["d"].median(),
            "shift_east_m": g["dx"].median(),
            "shift_north_m": g["dy"].median(),
        }
    ).reindex(range(n_chips))
    out["matched"] = out["matched"].fillna(0).astype(int)
    return out.reset_index(drop=True)


def _lines(geoms, mask: shapely.Geometry) -> tuple[np.ndarray, np.ndarray]:
    """Parts of `geoms` inside `mask` as single LineStrings, and the index of their source."""
    clipped = shapely.intersection(np.asarray(geoms, dtype=object), mask)
    parts, idx = shapely.get_parts(clipped, return_index=True)
    keep = (shapely.get_type_id(parts) == 1) & (shapely.length(parts) > 0)  # LineString
    return parts[keep], idx[keep]


def class_rows(
    tol: float,
    o_w: np.ndarray,
    o_group: np.ndarray,
    d_o: np.ndarray,
    h_w: np.ndarray,
    d_h: np.ndarray,
    h_keys: dict[str, np.ndarray],
) -> list[dict]:
    """Commission per OSM class group, and the 3 to 10 m share of human length per nearest-way key.

    `o_group` holds the class group of each OSM sample. `h_keys` maps a key name to the value of
    the nearest OSM way for each human sample; samples without a way within the window are skipped.
    """
    rows = []
    near_o, far_o = (d_o > tol) & np.isfinite(d_o), np.isinf(d_o)
    for g in np.unique(o_group):
        m = o_group == g
        km = o_w[m].sum() / 1e3
        rows.append(
            {"side": "osm", "by": "class", "key": g, "km": km, "share": km * 1e3 / o_w.sum()}
            | {"near": _share(o_w[m], near_o[m]), "far": _share(o_w[m], far_o[m])}
        )
    ok = np.isfinite(d_h)
    for by, values in h_keys.items():
        for g in np.unique(values[ok]):
            m = ok & (values == g)
            km = h_w[m].sum() / 1e3
            rows.append(
                {"side": "human", "by": by, "key": g, "km": km, "share": km * 1e3 / h_w[ok].sum()}
                | {"near": _share(h_w[m], d_h[m] > tol), "far": np.nan}
            )
    return rows


def _human(chips: pd.DataFrame, crs: str) -> np.ndarray:
    frames = [gpd.read_file(raw_dir() / p) for p in chips["raw_label"]]
    frames = [f.set_crs("EPSG:4326") if f.crs is None else f for f in frames if not f.empty]
    if not frames:
        return np.empty(0, dtype=object)
    geoms = pd.concat([f.to_crs(crs).geometry for f in frames], ignore_index=True)
    merged = shapely.line_merge(shapely.union_all(geoms.dropna().to_numpy()))  # removes duplicates
    return shapely.get_parts(merged)


def _share(weights: np.ndarray, far: np.ndarray) -> float:
    return float(weights[far].sum() / weights.sum()) if weights.sum() > 0 else float("nan")


def noise_table(
    chips: pd.DataFrame, cfg: DictConfig
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The AOI table, the per-chip table, and the class table.

    The AOI table has one row per AOI plus an `all` row; lengths in km, shares in [0, 1], offsets
    in m. The per-chip table holds, per training chip and snapshot, the matched human samples and
    their median offset and shift. Medians of chips with few matched samples are noisy. The class
    table is described in the module docstring.
    """
    nc = cfg.noise
    tol, window, step = nc.tolerance_m, nc.offset_window_m, nc.step_m
    processed = gpd.read_parquet(data_dir() / cfg.root / "processed.parquet")
    rows, sums, per_chip, classes = [], [], [], []
    for key in cfg.aois:
        train = chips[(chips["aoi"] == key) & (chips["split"] == "train") & chips["has_human"]]
        train = train[train["id"].isin(processed["id"])]
        if train.empty:
            continue
        crs = aoi_crs(chip_index(key, zoom=cfg.tile_filter.zoom))
        fp = processed[processed["id"].isin(train["id"])].to_crs(crs)
        footprint = shapely.union_all(fp.geometry.to_numpy())
        reach = footprint.buffer(window)
        human = _lines(_human(train, crs), footprint)[0]
        h_pts, h_w = sample_points(human, step)
        osm, osm_ref, ways = {}, {}, {}
        for snap in SNAPSHOTS:
            gdf = load_roads(key, snap, cfg).to_crs(crs)
            geoms = gdf.geometry.to_numpy()
            osm[snap], osm_ref[snap] = _lines(geoms, footprint), _lines(geoms, reach)
            oneway = gdf["oneway"].astype(str).str.lower().isin(ONEWAY).to_numpy()
            ways[snap] = {
                "class": class_group(gdf["highway"]),
                "oneway": np.where(oneway, "oneway", "two-way").astype(object),
            }
        row = {"aoi": key, "chips": len(train), "human_km": h_w.sum() / 1e3}
        s = {"aoi": key, "h_w": h_w.sum()}
        owner = chip_of(h_pts, fp.geometry.to_numpy())
        chip_rows = [pd.DataFrame({"id": fp["id"].to_numpy(), "aoi": key})]
        chip_rows[0]["human_samples"] = np.bincount(owner[owner >= 0], minlength=len(fp))
        for snap in SNAPSHOTS:
            (o_lines, o_src), (r_lines, r_src) = osm[snap], osm_ref[snap]
            o_pts, o_w = sample_points(o_lines, step)
            d_h, v_h, n_h = nearest_line(h_pts, r_lines, window)
            d_o = nearest_distance(o_pts, human, window)
            way_of = np.where(n_h >= 0, r_src[np.maximum(n_h, 0)], -1)
            h_keys = {by: np.where(way_of >= 0, v[way_of], "") for by, v in ways[snap].items()}
            o_group = ways[snap]["class"][o_src[sample_owner(o_lines, step)]]
            classes += [
                {"aoi": key, "snapshot": snap} | r
                for r in class_rows(tol, o_w, o_group, d_o, h_w, d_h, h_keys)
            ]
            row[f"osm_{snap}_km"] = o_w.sum() / 1e3
            row[f"omission_{snap}"] = _share(h_w, d_h > tol)
            row[f"commission_{snap}"] = _share(o_w, d_o > tol)
            row[f"omission_far_{snap}"] = _share(h_w, np.isinf(d_h))
            row[f"commission_far_{snap}"] = _share(o_w, np.isinf(d_o))
            matched = np.isfinite(d_h)
            row[f"offset_median_{snap}_m"] = (
                float(np.median(d_h[matched])) if matched.any() else np.nan
            )
            for k, axis in enumerate(("east", "north")):
                row[f"shift_{axis}_{snap}_m"] = (
                    float(np.median(v_h[matched, k])) if matched.any() else np.nan
                )
            medians = chip_medians(owner, d_h, v_h, len(fp))
            # offset_median_m -> offset_median_now_m, as in the AOI table
            medians.columns = [
                f"{c.removesuffix('_m')}_{snap}" + ("_m" if c.endswith("_m") else "")
                for c in medians.columns
            ]
            chip_rows.append(medians)
            s |= {
                f"o_w_{snap}": o_w.sum(),
                f"omit_{snap}": h_w[d_h > tol].sum(),
                f"commit_{snap}": o_w[d_o > tol].sum(),
                f"omit_far_{snap}": h_w[np.isinf(d_h)].sum(),
                f"commit_far_{snap}": o_w[np.isinf(d_o)].sum(),
            }
        now_pts, now_w = sample_points(osm["now"][0], step)
        date_pts, date_w = sample_points(osm["date"][0], step)
        far_now = nearest_distance(now_pts, osm_ref["date"][0], tol) > tol
        far_date = nearest_distance(date_pts, osm_ref["now"][0], tol) > tol
        row["added_since_date"] = _share(now_w, far_now)
        row["removed_since_date"] = _share(date_w, far_date)
        s |= {"added": now_w[far_now].sum(), "removed": date_w[far_date].sum()}
        rows.append(row)
        sums.append(s)
        per_chip.append(pd.concat(chip_rows, axis=1))
    table = pd.DataFrame(rows)
    if len(sums) > 1:
        t = pd.DataFrame(sums).drop(columns="aoi").sum()
        total = {"aoi": "all", "chips": int(table["chips"].sum()), "human_km": t["h_w"] / 1e3}
        for snap in SNAPSHOTS:
            total[f"osm_{snap}_km"] = t[f"o_w_{snap}"] / 1e3
            total[f"omission_{snap}"] = t[f"omit_{snap}"] / t["h_w"]
            total[f"commission_{snap}"] = t[f"commit_{snap}"] / t[f"o_w_{snap}"]
            total[f"omission_far_{snap}"] = t[f"omit_far_{snap}"] / t["h_w"]
            total[f"commission_far_{snap}"] = t[f"commit_far_{snap}"] / t[f"o_w_{snap}"]
            for col in ("offset_median", "shift_east", "shift_north"):
                total[f"{col}_{snap}_m"] = np.nan  # medians do not pool; see the AOI rows
        total["added_since_date"] = t["added"] / t["o_w_now"]
        total["removed_since_date"] = t["removed"] / t["o_w_date"]
        table = pd.concat([table, pd.DataFrame([total])], ignore_index=True)
    chip_table = pd.concat(per_chip, ignore_index=True) if per_chip else pd.DataFrame()
    return table.round(4), chip_table.round(3), pd.DataFrame(classes).round(4)
