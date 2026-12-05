"""SpaceNet chip index and image preprocessing for Track A.

Each chip is stretched per band from its 2nd to its 98th percentile and warped to a 0.6 m grid in
the UTM zone of its AOI. Grid origins snap to multiples of the GSD, so neighbouring chips align.
"""

from __future__ import annotations

import logging
import math
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import geopandas as gpd
import mercantile
import numpy as np
import rasterio
import shapely
from affine import Affine
from rasterio.enums import Resampling
from rasterio.features import shapes
from rasterio.transform import from_origin
from rasterio.warp import reproject, transform_bounds
from shapely.geometry import shape

from orx.data.download import http_session, list_s3
from orx.data.spacenet import AOIS, BUCKET, raw_dir, relpath
from orx.paths import data_dir

log = logging.getLogger(__name__)
CHIP_RE = re.compile(r"(AOI_\d+_[A-Za-z]+)_(?:PS-RGB|geojson_roads_speed)_(\w+)\.(?:tif|geojson)$")
GDAL_REMOTE = {
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif",
}
WGS84 = "EPSG:4326"


def chip_id(name: str) -> str:
    """SN3_roads_train_AOI_2_Vegas_PS-RGB_img1.tif -> AOI_2_Vegas_img1"""
    m = CHIP_RE.search(name)
    if m is None:
        raise ValueError(f"not a SpaceNet road chip name: {name}")
    return f"{m.group(1)}_{m.group(2)}"


def index_path(aoi: str) -> Path:
    return data_dir() / "track_a" / "index" / f"{aoi}.parquet"


def _bounds_wgs84(path: str) -> tuple[tuple[float, float, float, float], str]:
    with rasterio.Env(**GDAL_REMOTE), rasterio.open(path) as src:
        return transform_bounds(src.crs, WGS84, *src.bounds), src.dtypes[0]


def chip_index(
    aoi: str, zoom: int = 15, workers: int = 16, force: bool = False
) -> gpd.GeoDataFrame:
    """One row per PS-RGB chip: footprint (EPSG:4326), zoom `zoom` tile of the centroid, label file.

    Headers come from local files when present and from the bucket otherwise, so the index exists
    before the imagery download ends.
    """
    out = index_path(aoi)
    if out.is_file() and not force:
        return gpd.read_parquet(out)
    a = AOIS[aoi]
    sess = http_session(workers)
    images = list_s3(BUCKET, f"spacenet/{a.challenge}/train/{a.name}/PS-RGB/", sess)
    labels = list_s3(BUCKET, f"spacenet/{a.challenge}/train/{a.name}/geojson_roads_speed/", sess)
    label_of = {chip_id(f.key): relpath(f) for f in labels if f.key.endswith(".geojson")}

    def header(f):
        local = raw_dir() / relpath(f)
        ok = local.is_file() and local.stat().st_size == f.size
        return _bounds_wgs84(str(local) if ok else f.url)

    with ThreadPoolExecutor(workers) as pool:
        headers = list(pool.map(header, images))
    rows = []
    for f, (bounds, dtype) in zip(images, headers, strict=True):
        cid = chip_id(f.key)
        lon, lat = (bounds[0] + bounds[2]) / 2, (bounds[1] + bounds[3]) / 2
        tile = mercantile.tile(lon, lat, zoom)
        rows.append(
            {
                "id": cid,
                "aoi": aoi,
                "raw_image": relpath(f),
                "raw_size": f.size,
                "raw_dtype": dtype,
                "raw_label": label_of.get(cid),
                "lon": lon,
                "lat": lat,
                "tile_x": tile.x,
                "tile_y": tile.y,
                "geometry": shapely.box(*bounds),
            }
        )
    gdf = gpd.GeoDataFrame(rows, geometry="geometry", crs=WGS84).sort_values(
        "id", ignore_index=True
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_parquet(out)
    log.info("%s: %d chips, %d with human labels", aoi, len(gdf), gdf["raw_label"].notna().sum())
    return gdf


def aoi_crs(index: gpd.GeoDataFrame) -> str:
    """UTM zone of the AOI centroid, shared by all chips of the AOI."""
    centre = gpd.GeoSeries([shapely.Point(index["lon"].mean(), index["lat"].mean())], crs=WGS84)
    return centre.estimate_utm_crs().to_string()


@dataclass(frozen=True)
class Grid:
    transform: Affine
    width: int
    height: int

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        x0, y1 = self.transform.c, self.transform.f
        return x0, y1 + self.transform.e * self.height, x0 + self.transform.a * self.width, y1


def chip_grid(bounds_wgs84: tuple[float, float, float, float], crs: str, gsd: float) -> Grid:
    """North-up grid in `crs` that covers the chip, with its origin on multiples of `gsd`."""
    left, bottom, right, top = transform_bounds(WGS84, crs, *bounds_wgs84, densify_pts=21)
    x0, y1 = math.floor(left / gsd) * gsd, math.ceil(top / gsd) * gsd
    width, height = math.ceil((right - x0) / gsd), math.ceil((y1 - bottom) / gsd)
    return Grid(from_origin(x0, y1, gsd, gsd), width, height)


def stretch(arr: np.ndarray, valid: np.ndarray, pct: tuple[float, float]):
    """Per-band percentile stretch of valid pixels to [0, 1]. Returns the array and the bounds."""
    if valid.any():
        lo, hi = np.percentile(arr[:, valid], pct, axis=1)
    else:
        lo, hi = np.zeros(arr.shape[0]), np.ones(arr.shape[0])
    scale = np.maximum(hi - lo, 1e-6)[:, None, None]
    out = np.clip((arr - lo[:, None, None]) / scale, 0.0, 1.0).astype(np.float32)
    out[:, ~valid] = np.nan
    return out, lo, hi


def prepare_image(src_path: Path, dst_path: Path, crs: str, grid: Grid, pct) -> dict:
    """Stretch, warp (bilinear), and write an 8-bit chip. 0 is no data; valid pixels are 1-255."""
    with rasterio.open(src_path) as src:
        arr = src.read().astype(np.float32)
        src_transform, src_crs = src.transform, src.crs
    valid = (arr > 0).any(axis=0)
    scaled, lo, hi = stretch(arr, valid, tuple(pct))
    dst = np.full((arr.shape[0], grid.height, grid.width), np.nan, np.float32)
    reproject(
        scaled,
        dst,
        src_transform=src_transform,
        src_crs=src_crs,
        src_nodata=np.nan,
        dst_transform=grid.transform,
        dst_crs=crs,
        dst_nodata=np.nan,
        resampling=Resampling.bilinear,
    )
    ok = np.isfinite(dst).all(axis=0)
    img = np.zeros(dst.shape, np.uint8)
    img[:, ok] = np.clip(np.rint(dst[:, ok] * 254.0) + 1.0, 1, 255).astype(np.uint8)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    profile = {
        "driver": "GTiff",
        "width": grid.width,
        "height": grid.height,
        "count": img.shape[0],
        "dtype": "uint8",
        "crs": crs,
        "transform": grid.transform,
        "nodata": 0,
        "compress": "deflate",
        "predictor": 2,
        "tiled": True,
        "blockxsize": 256,
        "blockysize": 256,
    }
    with rasterio.open(dst_path, "w", **profile) as dst_file:
        dst_file.write(img)
    stats = {f"p_lo_b{i}": float(v) for i, v in enumerate(lo)}
    stats |= {f"p_hi_b{i}": float(v) for i, v in enumerate(hi)}
    return {"valid": ok, **stats}


def valid_footprint(valid: np.ndarray, transform: Affine, tolerance: float) -> shapely.Geometry:
    """Polygon of the valid pixels, simplified by `tolerance` map units."""
    parts = [
        shape(g)
        for g, v in shapes(valid.astype(np.uint8), mask=valid, transform=transform)
        if v == 1
    ]
    return shapely.union_all(parts).simplify(tolerance) if parts else shapely.Polygon()
