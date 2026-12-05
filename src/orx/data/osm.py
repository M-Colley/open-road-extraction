"""OSM road snapshots from the Overpass API.

Both snapshots are attic queries (`[date:...]`): one at the imagery date of each AOI and one at the
fixed date `osm.current_date`. The shared query isolates the effect of the label date, and the
current snapshot stays reproducible.

Each grid cell of `osm.cell_deg` degrees that touches the query area sends one query for road ways
with inline geometry (`out tags geom`). A cell that hits the server's memory or time limit splits
into four. The osmnx query form (one statement per tag value plus node recursion) ran out of server
memory on attic queries, and osmnx merges such failed responses as empty results.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from datetime import UTC, datetime
from pathlib import Path

import geopandas as gpd
import mercantile
import numpy as np
import pandas as pd
import shapely
from omegaconf import DictConfig

from orx.config import load_data_config
from orx.data.spacenet import AOIS
from orx.paths import data_dir, results_dir

log = logging.getLogger(__name__)
SNAPSHOTS = ("date", "now")
TAG_COLUMNS = ["highway", "lanes", "width", "oneway", "service", "surface", "name"]
LIMIT_REMARKS = ("out of memory", "timed out")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")


def snapshot_path(aoi: str, snapshot: str) -> Path:
    return data_dir() / "raw" / "osm" / snapshot / f"{aoi}.parquet"


def snapshot_date(aoi: str, snapshot: str, cfg: DictConfig) -> str:
    if snapshot not in SNAPSHOTS:
        raise ValueError(f"unknown snapshot {snapshot!r}; expected one of {SNAPSHOTS}")
    return AOIS[aoi].date if snapshot == "date" else str(cfg.osm.current_date)


def query_area(footprints, zoom: int, pad_deg: float) -> shapely.Geometry:
    """Union of the zoom `zoom` tiles that touch any footprint (EPSG:4326), padded in degrees."""
    tiles = {t for g in footprints for t in mercantile.tiles(*g.bounds, zooms=zoom)}
    boxes = [shapely.box(*mercantile.bounds(t)) for t in tiles]
    return shapely.union_all(boxes).buffer(pad_deg, join_style="mitre")


def area_km2(geom: shapely.Geometry) -> float:
    s = gpd.GeoSeries([geom], crs="EPSG:4326")
    return float(s.to_crs(s.estimate_utm_crs()).area.iloc[0] / 1e6)


def grid_cells(area: shapely.Geometry, cell_deg: float) -> list[tuple[float, float, float, float]]:
    """Bounds (west, south, east, north) of the part of `area` inside each grid cell."""
    minx, miny, maxx, maxy = area.bounds
    cells = []
    for x in np.arange(minx, maxx, cell_deg):
        for y in np.arange(miny, maxy, cell_deg):
            # An intersection can hold lines where the area touches the cell along an edge.
            parts = shapely.get_parts(shapely.box(x, y, x + cell_deg, y + cell_deg) & area)
            parts = parts[shapely.area(parts) > 0]
            if len(parts):
                cells.append(tuple(shapely.total_bounds(parts).tolist()))
    return cells


def overpass_ql(bounds, date: str, values) -> str:
    """Road ways in `bounds` (west, south, east, north) on `date`, with tags and geometry."""
    west, south, east, north = bounds
    bbox = ",".join(
        f"{v:.6f}" if isinstance(v, float) else str(v) for v in (south, west, north, east)
    )
    return (
        f'[out:json][timeout:600][date:"{date}T00:00:00Z"];'
        f'way["highway"~"^({"|".join(values)})$"]({bbox});'
        "out tags geom;"
    )


class OverpassLimitError(RuntimeError):
    """The server stopped a query at its memory or time limit."""


def run_query(query: str, url: str, cache: Path, attempts: int = 60, pause_s: float = 60.0) -> dict:
    """POST one query, cached on disk by server and query text.

    Network errors, busy answers (HTTP 429 and 502 to 504), invalid JSON, and remarks other than
    a memory or time limit repeat after `pause_s`. Other HTTP errors raise at once.
    """
    import requests

    from orx.data.download import http_session

    endpoint = url.rstrip("/") + "/interpreter"
    key = hashlib.sha256(f"{endpoint}\n{query}".encode()).hexdigest()[:32]
    path = cache / f"{key}.json"
    if path.is_file():
        return json.loads(path.read_text())
    sess = http_session(1)
    problem = ""
    for attempt in range(1, attempts + 1):
        if attempt > 1:
            log.warning("Overpass attempt %d of %d failed: %s", attempt - 1, attempts, problem)
            time.sleep(pause_s)
        try:
            r = sess.post(endpoint, data={"data": query}, timeout=(30, 900))
        except requests.RequestException as e:
            problem = repr(e)
            continue
        if r.status_code in (429, 502, 503, 504):
            problem = f"HTTP {r.status_code} {r.reason}"
            continue
        r.raise_for_status()
        try:
            result = r.json()
        except ValueError as e:
            problem = f"invalid JSON: {e}"
            continue
        remark = result.get("remark")
        if remark and any(k in remark for k in LIMIT_REMARKS):
            raise OverpassLimitError(remark)
        if remark:
            problem = f"remark: {remark}"
            continue
        cache.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result))
        return result
    raise RuntimeError(f"{url} failed {attempts} times; last problem: {problem}")


def fetch_cell(bounds, date: str, osm: DictConfig, cache: Path, depth: int = 0) -> list[dict]:
    """Responses for one cell. The cell splits into four when the server hits a limit."""
    try:
        return [run_query(overpass_ql(bounds, date, osm.query_values), osm.overpass_url, cache)]
    except OverpassLimitError as e:
        if depth >= osm.max_split_depth:
            raise
        log.info("splitting cell %s: %s", tuple(round(b, 4) for b in bounds), e)
        west, south, east, north = bounds
        xm, ym = (west + east) / 2, (south + north) / 2
        quads = [
            (west, south, xm, ym),
            (xm, south, east, ym),
            (west, ym, xm, north),
            (xm, ym, east, north),
        ]
        return [r for q in quads for r in fetch_cell(q, date, osm, cache, depth + 1)]


def ways_frame(responses: list[dict]) -> gpd.GeoDataFrame:
    """Unique ways with their tags and full geometry (EPSG:4326)."""
    rows = {}
    for res in responses:
        for el in res.get("elements", []):
            if el.get("type") != "way":
                continue
            coords = [(p["lon"], p["lat"]) for p in el.get("geometry") or [] if p]
            if len(coords) < 2:
                continue
            tags = el.get("tags", {})
            rows[el["id"]] = {
                "osmid": el["id"],
                **{c: tags.get(c) for c in TAG_COLUMNS},
                "geometry": shapely.LineString(coords),
            }
    columns = ["osmid", *TAG_COLUMNS, "geometry"]
    gdf = gpd.GeoDataFrame(list(rows.values()), columns=columns, geometry="geometry", crs=4326)
    gdf[TAG_COLUMNS] = gdf[TAG_COLUMNS].astype("string")
    return gdf.sort_values("osmid", ignore_index=True)


def fetch(area: shapely.Geometry, date: str, osm: DictConfig) -> tuple[gpd.GeoDataFrame, str]:
    """Road ways inside `area` on `date` at 00:00 UTC, and the oldest server data timestamp."""
    cache = data_dir() / "cache" / "overpass"
    cells = grid_cells(area, osm.cell_deg)
    responses = []
    for i, cell in enumerate(cells, 1):
        responses += fetch_cell(cell, date, osm, cache)
        log.info("cell %d of %d done", i, len(cells))
    base = min(r["osm3s"]["timestamp_osm_base"] for r in responses)
    return ways_frame(responses), base


def download(
    aois: list[str] | None = None, workers: int = 16, verify: bool = False, force: bool = False
) -> pd.DataFrame:
    """Fetch the date-matched and the current snapshot for each AOI. Cached per AOI and snapshot."""
    from orx.data.tiles import chip_index

    cfg = load_data_config("spacenet")
    rows = []
    for key in aois or list(cfg.aois):
        area = None
        for snap in SNAPSHOTS:
            path = snapshot_path(key, snap)
            meta_path = path.with_suffix(".json")
            if force or not (path.is_file() and meta_path.is_file()):
                if area is None:
                    footprints = chip_index(key, workers=workers).geometry
                    area = query_area(footprints, cfg.tile_filter.zoom, cfg.osm.pad_deg)
                date = snapshot_date(key, snap, cfg)
                log.info(
                    "Overpass: %s, %s snapshot at %s, %.0f km2", key, snap, date, area_km2(area)
                )
                gdf, base = fetch(area, date, cfg.osm)
                if base[:10] < date:
                    raise RuntimeError(
                        f"{cfg.osm.overpass_url} holds data up to {base}, not {date}"
                    )
                path.parent.mkdir(parents=True, exist_ok=True)
                gdf.to_parquet(path)
                meta = {
                    "aoi": key,
                    "snapshot": snap,
                    "date": date,
                    "n_ways": len(gdf),
                    "area_km2": round(area_km2(area), 2),
                    "overpass_url": cfg.osm.overpass_url,
                    "server_timestamp_osm_base": base,
                    "query": overpass_ql(("W", "S", "E", "N"), date, cfg.osm.query_values),
                    "retrieved_utc": datetime.now(UTC).isoformat(timespec="seconds"),
                }
                meta_path.write_text(json.dumps(meta, indent=2))
            meta = json.loads(meta_path.read_text())
            with path.open("rb") as f:
                sha = hashlib.file_digest(f, "sha256").hexdigest()
            rel = path.relative_to(data_dir()).as_posix()
            rows.append({**meta, "path": rel, "size": path.stat().st_size, "sha256": sha})
    table = pd.DataFrame(rows)
    out = results_dir() / "data" / "osm_snapshots.csv"
    if out.is_file():
        old = pd.read_csv(out)
        keys = table.set_index(["aoi", "snapshot"]).index
        old = old[~old.set_index(["aoi", "snapshot"]).index.isin(keys)]
        table = pd.concat([old, table], ignore_index=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.sort_values(["aoi", "snapshot"]).to_csv(out, index=False, lineterminator="\n")
    return table


def _first_number(s: object) -> float:
    m = _NUMBER.search(s) if isinstance(s, str) else None
    return float(m.group().replace(",", ".")) if m else np.nan


def parse_width(s: object) -> float:
    """OSM `width` in metres; values in feet (12', 12 ft) are converted."""
    value = _first_number(s)
    return value * 0.3048 if isinstance(s, str) and ("'" in s or "ft" in s) else value


def parse_lanes(s: object) -> float:
    """OSM `lanes`; the largest integer for multi-valued tags such as 2;3."""
    nums = [int(x) for x in re.findall(r"\d+", s)] if isinstance(s, str) else []
    return float(max(nums)) if nums and 0 < max(nums) <= 12 else np.nan


def road_width(df: pd.DataFrame, lab: DictConfig) -> np.ndarray:
    """Class-aware width: a plausible `width` tag, else lanes x lane width, else default lanes."""
    highway = df["highway"].astype(str)
    lane_w = np.where(highway.isin(list(lab.major)), lab.major_lane_width_m, lab.lane_width_m)
    defaults = dict(lab.default_lanes)
    default_lanes = np.array(
        [lab.link_lanes if h.endswith("_link") else defaults.get(h, 2) for h in highway], float
    )
    width = df["width"].map(parse_width).to_numpy(float, copy=True)
    width[(width < lab.min_width_m) | (width > lab.max_width_m)] = np.nan
    lanes = df["lanes"].map(parse_lanes).to_numpy(float)
    out = np.where(
        np.isfinite(width), width, np.where(np.isfinite(lanes), lanes, default_lanes) * lane_w
    )
    return np.clip(out, lab.min_width_m, lab.max_width_m)


def road_classes(cfg: DictConfig) -> list[str]:
    return [*cfg.osm.roads, *(["track"] if cfg.osm.track else [])]


def load_roads(aoi: str, snapshot: str, cfg: DictConfig) -> gpd.GeoDataFrame:
    """Road ways of one snapshot after the class filter, with `width_m` (EPSG:4326)."""
    path = snapshot_path(aoi, snapshot)
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing; run `orx data osm --aoi {aoi}` first")
    gdf = gpd.read_parquet(path)
    gdf = gdf[gdf["highway"].isin(road_classes(cfg))].reset_index(drop=True)
    gdf["width_m"] = road_width(gdf, cfg.labels)
    return gdf
