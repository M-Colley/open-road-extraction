"""Track B download: PDOK 8 cm orthophotos, BGT road surfaces, and Rijkswaterstaat markings.

Every region is a square of `region_blocks` blocks of `block_px` pixels on a grid of EPSG:28992
with its origin at (0, 0). Images come from the PDOK WMS as one JPEG per block with a world file.
BGT (OGC API Features) and GDR (ArcGIS MapServer) are fetched per region and stored as GeoParquet.
"""

from __future__ import annotations

import hashlib
import logging
import math
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path

import geopandas as gpd
import pandas as pd
import requests
from omegaconf import DictConfig, OmegaConf
from PIL import Image

from orx.data.download import CHUNK, MANIFEST_COLUMNS, http_session
from orx.paths import configs_dir, data_dir

log = logging.getLogger(__name__)
CRS_URI = "http://www.opengis.net/def/crs/EPSG/0/28992"
CELL_M = 1152.0  # divides the 4,608 m region side
MANIFEST_DIRS = ("images", "bgt", "gdr")
TIMEOUT = 120


def load_cfg() -> DictConfig:
    return OmegaConf.load(configs_dir() / "data" / "nl.yaml")


def root(cfg: DictConfig) -> Path:
    return data_dir() / cfg.root


def block_m(cfg: DictConfig) -> float:
    return cfg.block_px * cfg.gsd_m


def region_blocks(cfg: DictConfig, region: str) -> pd.DataFrame:
    """Blocks of one region: a square of `region_blocks` blocks around the region center."""
    n, bm = cfg.region_blocks, block_m(cfg)
    cx, cy = cfg.regions[region].center
    bx0 = math.floor((cx - n * bm / 2) / bm)
    by0 = math.floor((cy - n * bm / 2) / bm)
    rows = []
    for bx in range(bx0, bx0 + n):
        for by in range(by0, by0 + n):
            x0, y0 = round(bx * bm, 6), round(by * bm, 6)
            rows.append(
                {
                    "block": f"b{bx}_{by}",
                    "region": region,
                    "kind": cfg.regions[region].kind,
                    "split": cfg.regions[region].split,
                    "bx": bx,
                    "by": by,
                    "x0": x0,
                    "y0": y0,
                    "x1": round(x0 + bm, 6),
                    "y1": round(y0 + bm, 6),
                }
            )
    return pd.DataFrame(rows)


def all_blocks(cfg: DictConfig, regions: list[str] | None = None) -> pd.DataFrame:
    regions = list(regions or cfg.regions)
    return pd.concat([region_blocks(cfg, r) for r in regions], ignore_index=True)


def region_bounds(cfg: DictConfig, region: str) -> tuple[float, float, float, float]:
    b = region_blocks(cfg, region)
    return float(b.x0.min()), float(b.y0.min()), float(b.x1.max()), float(b.y1.max())


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_bytes(data)
    tmp.replace(path)


def _atomic_parquet(gdf: gpd.GeoDataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    gdf.to_parquet(tmp)
    tmp.replace(path)


def _empty_gdf() -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame({"geometry": gpd.GeoSeries([], crs="EPSG:28992")}, crs="EPSG:28992")


# Imagery


def image_path(cfg: DictConfig, region: str, block: str) -> Path:
    return root(cfg) / "images" / region / f"{block}.jpg"


def _decodes(path: Path, px: int) -> bool:
    try:
        with Image.open(path) as im:
            im.load()
            return im.mode == "RGB" and im.size == (px, px)
    except (OSError, ValueError):
        return False


def fetch_image(sess: requests.Session, cfg: DictConfig, row) -> bytes:
    """Request one block from the WMS and check status, content type, and decoded size."""
    px = cfg.block_px
    params = {
        "SERVICE": "WMS",
        "VERSION": "1.3.0",
        "REQUEST": "GetMap",
        "LAYERS": cfg.imagery.layer,
        "STYLES": "",
        "CRS": "EPSG:28992",
        "BBOX": f"{row['x0']},{row['y0']},{row['x1']},{row['y1']}",
        "WIDTH": px,
        "HEIGHT": px,
        "FORMAT": "image/jpeg",
    }
    r = sess.get(cfg.imagery.wms, params=params, timeout=TIMEOUT)
    ctype = r.headers.get("Content-Type", "")
    if r.status_code != 200 or not ctype.startswith("image/jpeg"):
        raise OSError(f"WMS {row['block']}: status {r.status_code}, {ctype}, {r.content[:200]!r}")
    with Image.open(BytesIO(r.content)) as im:
        im.load()
        if im.mode != "RGB" or im.size != (px, px):
            raise OSError(f"WMS {row['block']}: got {im.mode} {im.size}")
    return r.content


def _world_file(cfg: DictConfig, row) -> str:
    g = cfg.gsd_m
    lines = [g, 0, 0, -g, row["x0"] + g / 2, row["y1"] - g / 2]
    return "\n".join(f"{v:.10g}" for v in lines) + "\n"


def _get_block(sess: requests.Session, cfg: DictConfig, row) -> None:
    path = image_path(cfg, row["region"], row["block"])
    _atomic_write(path, fetch_image(sess, cfg, row))
    path.with_suffix(".jgw").write_text(_world_file(cfg, row), newline="\n")


def download_images(
    cfg: DictConfig, regions: list[str], workers: int | None = None, force: bool = False
) -> int:
    """Fetch the missing blocks of `regions`. Returns the number of blocks downloaded."""
    workers = workers or cfg.imagery.workers
    blocks = all_blocks(cfg, regions)
    todo = [
        r
        for r in blocks.to_dict("records")
        if force
        or not _decodes(image_path(cfg, r["region"], r["block"]), cfg.block_px)
        or not image_path(cfg, r["region"], r["block"]).with_suffix(".jgw").is_file()
    ]
    log.info("%d of %d image blocks to download", len(todo), len(blocks))
    sess = http_session(workers)
    with ThreadPoolExecutor(workers) as pool:
        for i, _ in enumerate(pool.map(lambda r: _get_block(sess, cfg, r), todo), 1):
            if i % 100 == 0:
                log.info("images %d of %d", i, len(todo))
    return len(todo)


# BGT


def _cells(bounds: tuple[float, float, float, float], size: float = CELL_M):
    xmin, ymin, xmax, ymax = bounds
    nx, ny = math.ceil((xmax - xmin) / size), math.ceil((ymax - ymin) / size)
    for i in range(nx):
        for j in range(ny):
            yield (
                xmin + i * size,
                ymin + j * size,
                min(xmin + (i + 1) * size, xmax),
                min(ymin + (j + 1) * size, ymax),
            )


def _bgt_cell(sess, cfg, collection: str, bbox) -> list[dict]:
    url = f"{cfg.bgt.api}/{collection}/items"
    params = {
        "bbox": ",".join(f"{v:.6f}".rstrip("0").rstrip(".") for v in bbox),
        "bbox-crs": CRS_URI,
        "crs": CRS_URI,
        "datetime": cfg.bgt.datetime,
        "limit": cfg.bgt.page,
        "f": "json",
    }
    feats = []
    while url:
        r = sess.get(url, params=params, timeout=TIMEOUT)
        r.raise_for_status()
        body = r.json()
        feats.extend(body.get("features", []))
        url = next((ln["href"] for ln in body.get("links", []) if ln.get("rel") == "next"), None)
        params = None  # the next href holds all parameters
    return feats


def fetch_bgt(sess, cfg: DictConfig, collection: str, bounds) -> gpd.GeoDataFrame:
    """All features of one BGT collection in `bounds`, queried per 1,152 m cell."""
    seen: dict[str, dict] = {}
    for cell in _cells(bounds):
        for f in _bgt_cell(sess, cfg, collection, cell):
            seen.setdefault(f["id"], f)
    if not seen:
        return _empty_gdf()
    feats = []
    for fid, f in seen.items():
        props = dict(f.get("properties") or {})
        props.setdefault("id", fid)
        feats.append({"type": "Feature", "geometry": f["geometry"], "properties": props})
    gdf = gpd.GeoDataFrame.from_features(feats, crs="EPSG:28992")
    if "relatieve_hoogteligging" in gdf:
        gdf["relatieve_hoogteligging"] = gdf["relatieve_hoogteligging"].astype(int)
    return gdf


def download_bgt(cfg: DictConfig, regions: list[str], force: bool = False) -> None:
    sess = http_session(1)
    for region in regions:
        bounds = region_bounds(cfg, region)
        for coll in cfg.bgt.collections:
            path = root(cfg) / "bgt" / region / f"{coll}.parquet"
            if path.is_file() and not force:
                continue
            gdf = fetch_bgt(sess, cfg, coll, bounds)
            _atomic_parquet(gdf, path)
            log.info("bgt %s %s: %d features", region, coll, len(gdf))


# GDR


def _gdr_params(bounds) -> dict:
    return {
        "where": "1=1",
        "geometry": ",".join(str(v) for v in bounds),
        "geometryType": "esriGeometryEnvelope",
        "inSR": 28992,
        "spatialRel": "esriSpatialRelIntersects",
    }


def fetch_gdr(sess, cfg: DictConfig, layer_id: int, bounds) -> gpd.GeoDataFrame:
    """All features of one GDR layer intersecting `bounds`, paged by objectid."""
    url = f"{cfg.gdr.mapserver}/{layer_id}/query"
    base = _gdr_params(bounds)
    r = sess.get(url, params={**base, "returnCountOnly": "true", "f": "json"}, timeout=TIMEOUT)
    r.raise_for_status()
    count = int(r.json()["count"])
    page, feats, k = cfg.gdr.page, [], 0
    while count:
        params = {
            **base,
            "outFields": "*",
            "returnGeometry": "true",
            "outSR": 28992,
            "orderByFields": "objectid",
            "f": "geojson",
            "resultOffset": k * page,
            "resultRecordCount": page,
        }
        r = sess.get(url, params=params, timeout=TIMEOUT)
        r.raise_for_status()
        got = r.json().get("features", [])
        feats.extend(got)
        k += 1
        if len(got) < page:
            break
    ids = {(f.get("properties") or {}).get("objectid", f.get("id")) for f in feats}
    if len(ids) != count:
        raise RuntimeError(f"GDR layer {layer_id}: {len(ids)} unique objectids, expected {count}")
    if not feats:
        return _empty_gdf()
    return gpd.GeoDataFrame.from_features(feats, crs="EPSG:28992")


def download_gdr(cfg: DictConfig, regions: list[str], force: bool = False) -> None:
    sess = http_session(1)
    for region in regions:
        bounds = region_bounds(cfg, region)
        for name, layer_id in cfg.gdr.layers.items():
            path = root(cfg) / "gdr" / region / f"{name}.parquet"
            if path.is_file() and not force:
                continue
            gdf = fetch_gdr(sess, cfg, layer_id, bounds)
            _atomic_parquet(gdf, path)
            log.info("gdr %s %s: %d features", region, name, len(gdf))


# Manifest


def _sha256(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(CHUNK):
            sha.update(chunk)
    return sha.hexdigest()


def write_manifest(cfg: DictConfig, verify: bool = False) -> pd.DataFrame:
    """Write root/sha256.csv for all files under images, bgt, and gdr."""
    base, manifest = root(cfg), root(cfg) / "sha256.csv"
    old = {}
    if manifest.is_file():
        df = pd.read_csv(manifest, dtype={"etag": str}, keep_default_na=False)
        old = df.set_index("path").to_dict("index")
    files = sorted(
        p.relative_to(base).as_posix()
        for d in MANIFEST_DIRS
        for p in (base / d).rglob("*")
        if p.is_file() and p.suffix != ".part"
    )
    rows = []
    for rel in files:
        size = (base / rel).stat().st_size
        prev = old.get(rel)
        if prev and prev["size"] == size and not verify:
            sha = prev["sha256"]
        else:
            sha = _sha256(base / rel)
            if verify and prev and prev["sha256"] != sha:
                raise RuntimeError(f"SHA-256 mismatch: {rel}")
        rows.append({"path": rel, "size": size, "etag": "", "sha256": sha})
    out = pd.DataFrame(rows, columns=MANIFEST_COLUMNS)
    out.to_csv(manifest, index=False, lineterminator="\n")
    return out


def download(
    workers: int | None = None,
    verify: bool = False,
    force: bool = False,
    aois: list[str] | None = None,
) -> pd.DataFrame:
    """Download images, BGT, and GDR for `aois` (default all regions) and write the manifest."""
    cfg = load_cfg()
    regions = list(aois or cfg.regions)
    unknown = set(regions) - set(cfg.regions)
    if unknown:
        raise ValueError(f"unknown regions: {sorted(unknown)}")
    base = root(cfg)
    base.mkdir(parents=True, exist_ok=True)
    all_blocks(cfg).to_csv(base / "blocks.csv", index=False, lineterminator="\n")
    download_images(cfg, regions, workers, force)
    download_bgt(cfg, regions, force)
    download_gdr(cfg, regions, force)
    return write_manifest(cfg, verify)
