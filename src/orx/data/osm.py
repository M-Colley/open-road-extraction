"""OSM road snapshots from the Overpass API through osmnx.

Both snapshots are attic queries (`[date:...]`): one at the imagery date of each AOI and one at the
fixed date `osm.current_date`. The shared query isolates the effect of the label date, and the
current snapshot stays reproducible.
"""

from __future__ import annotations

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


def server_timestamp(url: str, attempts: int = 60, pause_s: float = 60.0) -> str:
    """`timestamp_osm_base` of an Overpass endpoint: the time up to which it holds data.

    Busy public instances answer 429, 502, or 504, so the request repeats every `pause_s` seconds.
    """
    import requests

    from orx.data.download import http_session

    sess = http_session(1)
    for attempt in range(1, attempts + 1):
        try:
            r = sess.post(
                url.rstrip("/") + "/interpreter", data={"data": "[out:json];out;"}, timeout=300
            )
            r.raise_for_status()
            return r.json()["osm3s"]["timestamp_osm_base"]
        except (requests.RequestException, ValueError, KeyError) as e:
            log.warning("Overpass status, attempt %d of %d: %s", attempt, attempts, e)
            if attempt < attempts:
                time.sleep(pause_s)
    raise RuntimeError(f"{url} did not answer in {attempts} attempts")


def incomplete_cache_entries(folder: Path) -> list[Path]:
    """Cached Overpass responses with a `remark`, which marks a runtime error or a timeout."""
    bad = []
    for p in folder.glob("*.json"):
        with p.open("rb") as fh:
            fh.seek(max(p.stat().st_size - 4096, 0))
            if b'"remark"' in fh.read():
                bad.append(p)
    return bad


def fetch(area: shapely.Geometry, date: str, osm: DictConfig) -> gpd.GeoDataFrame:
    """Ways tagged `highway` in `osm.query_values` inside `area` on `date` at 00:00 UTC."""
    import osmnx as ox

    cache = data_dir() / "cache" / "osmnx"
    ox.settings.cache_folder = str(cache)
    ox.settings.log_file = True  # progress and retries also reach the orx log
    ox.settings.logs_folder = str(data_dir() / "logs" / "osmnx")
    ox.settings.overpass_url = osm.overpass_url
    ox.settings.overpass_rate_limit = False  # osmnx still pauses and retries on 429, 502, and 504
    ox.settings.requests_timeout = 900
    ox.settings.max_query_area_size = osm.max_query_area_km2 * 1e6
    ox.settings.overpass_settings = (
        "[out:json][timeout:{timeout}]{maxsize}" + f'[date:"{date}T00:00:00Z"]'
    )
    gdf = ox.features.features_from_polygon(area, tags={"highway": list(osm.query_values)})
    bad = incomplete_cache_entries(cache)
    if bad:
        for p in bad:
            p.unlink()
        raise RuntimeError(
            f"{len(bad)} Overpass responses were incomplete; removed from cache, rerun"
        )
    ways = gdf[gdf.index.get_level_values(0) == "way"]
    ways = ways[ways.geom_type.isin(["LineString", "MultiLineString"])]
    out = ways.reindex(columns=[*TAG_COLUMNS, "geometry"]).copy()
    out[TAG_COLUMNS] = out[TAG_COLUMNS].astype("string")
    out.index = pd.Index(ways.index.get_level_values(1), name="osmid")
    return gpd.GeoDataFrame(out.reset_index(), geometry="geometry", crs="EPSG:4326")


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
                base = server_timestamp(cfg.osm.overpass_url)
                if base[:10] < date:
                    raise RuntimeError(
                        f"{cfg.osm.overpass_url} holds data up to {base}, before {date}"
                    )
                log.info(
                    "Overpass: %s, %s snapshot at %s, %.0f km2", key, snap, date, area_km2(area)
                )
                gdf = fetch(area, date, cfg.osm)
                path.parent.mkdir(parents=True, exist_ok=True)
                gdf.to_parquet(path)
                import osmnx as ox

                meta = {
                    "aoi": key,
                    "snapshot": snap,
                    "date": date,
                    "n_ways": len(gdf),
                    "area_km2": round(area_km2(area), 2),
                    "overpass_url": cfg.osm.overpass_url,
                    "server_timestamp_osm_base": base,
                    "osmnx": ox.__version__,
                    "retrieved_utc": datetime.now(UTC).isoformat(timespec="seconds"),
                }
                meta_path.write_text(json.dumps(meta, indent=2))
            meta = json.loads(meta_path.read_text())
            rows.append({**meta, "path": path.relative_to(data_dir()).as_posix()})
            rows[-1]["size"] = path.stat().st_size
    table = pd.DataFrame(rows)
    out = results_dir() / "data" / "osm_snapshots.csv"
    if out.is_file():
        old = pd.read_csv(out)
        old = old[
            ~old.set_index(["aoi", "snapshot"]).index.isin(
                table.set_index(["aoi", "snapshot"]).index
            )
        ]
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
