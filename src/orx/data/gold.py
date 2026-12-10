"""Gold test set T1: tile selection, Label Studio tasks, label rasters, and annotator agreement.

`select` draws tiles of 512 px at 8 cm. The Dutch tiles come from the Zoetermeer test blocks. The
Swiss tiles come from SWISSIMAGE 10 cm around Winterthur, resampled to 8 cm by area interpolation
(GDAL `average`, which weights each source pixel by its overlap with the target pixel). Each country
has three rules: tiles centered on OSM nodes of marked crossings, on OSM nodes of traffic signals,
stop signs, and give-way signs, and on random points. Candidates are drawn in a seeded order. A
tile lies inside one block (one SWISSIMAGE sheet in Switzerland) and overlaps no other tile.

`tasks` writes Label Studio tasks with the images embedded, so the files work on any machine. The
Dutch tasks carry pre-annotations from the automatic labels: the carriageway of the label raster
and the GDR markings. `labels` turns a Label Studio export into five-band label rasters. Surface
and crossings are the drawn polygons. Lines, stop lines, and arrows are the paint inside the drawn
corridors, found as in the automatic labels: the white top-hat above max(Otsu, 20). Paint drawn as
another marking is unknown in the marking layers, as in the automatic labels. `agreement` compares
the two annotators per layer by pixel IoU and Cohen's kappa (docs/annotation_guide.md).
`labels` also writes `manifest_<annotator>.csv`, the evaluation manifest of the annotator's
tiles with the country as the split, which the targets `t1_nl` and `t1_ch` read, and
`vectors_<annotator>.csv`, every region in pixel coordinates (WKT), which E-B6 reads.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import rasterio
import shapely
from affine import Affine
from omegaconf import DictConfig, OmegaConf
from rasterio.features import rasterize, shapes
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject
from rasterio.windows import Window
from shapely.affinity import affine_transform
from shapely.geometry import shape

from orx.paths import configs_dir, data_dir, results_dir

log = logging.getLogger(__name__)
RULES = ("crossing", "signal", "random")
LAYERS = ("surface", "line", "crossing", "stop", "arrow")
IGNORE = 255
# Label Studio labels with their colors (Paul Tol's palettes). Paths avoid red, which marks the
# selected path in Label Studio.
AREA_LABELS = {
    "surface": "#0077BB",
    "not surface": "#BBBBBB",
    "crossing": "#EE7733",
    "arrow": "#EE3377",
    "other marking": "#999933",
}
PATH_LABELS = {
    "line": "#33BBEE",
    "wide line": "#009988",
    "stop line": "#DDAA33",
    "give way": "#AA4499",
}
LINE_PATHS, STOP_PATHS = ("line", "wide line"), ("stop line", "give way")


def load_cfg() -> DictConfig:
    return OmegaConf.load(configs_dir() / "data" / "gold.yaml")


def root(cfg: DictConfig) -> Path:
    return data_dir() / cfg.root


def seeded_order(keys, seed: int, salt: str) -> list:
    """Keys sorted by the SHA-256 hash of `seed/salt/key`."""
    return sorted(keys, key=lambda k: hashlib.sha256(f"{seed}/{salt}/{k}".encode()).hexdigest())


# Tile geometry. A tile is (i, j): its left column and its top row in units of the GSD, counted
# from the origin of the CRS, so j grows to the north.


def tile_index(x: float, y: float, gsd: float, px: int) -> tuple[int, int]:
    """Tile centered on (x, y), snapped to the pixel grid."""
    return round(x / gsd) - px // 2, round(y / gsd) + px // 2


def tile_bounds(i: int, j: int, gsd: float, px: int) -> tuple[float, float, float, float]:
    return i * gsd, (j - px) * gsd, (i + px) * gsd, j * gsd


def nl_block(i: int, j: int, px: int, block_px: int) -> tuple[int, int] | None:
    """Block (bx, by) that holds the tile, or None when the tile crosses a block edge."""
    bx, by = i // block_px, (j - px) // block_px
    if (i + px - 1) // block_px != bx or (j - 1) // block_px != by:
        return None
    return bx, by


def ch_sheet(i: int, j: int, px: int, gsd: float, sheet_m: float) -> tuple[int, int] | None:
    """SWISSIMAGE sheet (east, north in km) that holds the tile, or None."""
    x0, y0, x1, y1 = tile_bounds(i, j, gsd, px)
    e, n = math.floor(x0 / sheet_m), math.floor(y0 / sheet_m)
    if math.floor((x1 - 1e-6) / sheet_m) != e or math.floor((y1 - 1e-6) / sheet_m) != n:
        return None
    return e, n


class Taken:
    """Accepted tiles of one country. Two tiles of equal size overlap when both offsets are
    below the side."""

    def __init__(self, px: int):
        self.px, self.ij = px, []

    def free(self, i: int, j: int) -> bool:
        return all(abs(i - a) >= self.px or abs(j - b) >= self.px for a, b in self.ij)

    def add(self, i: int, j: int) -> None:
        self.ij.append((i, j))


def second_counts(counts: dict, total: int) -> dict[tuple[str, str], int]:
    """Tiles of the second annotator per (country, rule): `total` split in the proportions of the
    selection rules by largest remainders. Ties go to the earlier group."""
    keys = [(c, r) for c in counts for r in RULES]
    n = sum(counts[c][r] for c, r in keys)
    quota = {k: total * counts[k[0]][k[1]] / n for k in keys}
    out = {k: math.floor(q + 1e-9) for k, q in quota.items()}
    rest = total - sum(out.values())
    for k in sorted(keys, key=lambda k: -(quota[k] - out[k]))[:rest]:
        out[k] += 1
    return out


# OSM


def node_rule(tags: dict, cfg: DictConfig) -> str | None:
    hw = tags.get("highway")
    if hw == "crossing":
        marked = (
            tags.get("crossing") in cfg.crossing_values
            or tags.get("crossing_ref") == "zebra"
            or tags.get("crossing:markings", "no") != "no"
        )
        return "crossing" if marked else None
    return "signal" if hw in cfg.signal_values else None


def osm_query(bbox: tuple[float, float, float, float], roads: list[str] | None = None) -> str:
    """Crossing and signal nodes, and optionally road ways, in a WGS84 box (w, s, e, n)."""
    w, s, e, n = bbox
    b = f"{s:.6f},{w:.6f},{n:.6f},{e:.6f}"
    q = (
        "[out:json][timeout:300];("
        f'node["highway"="crossing"]({b});'
        f'node["highway"~"^(traffic_signals|stop|give_way)$"]({b});'
    )
    if roads:
        q += f'way["highway"~"^({"|".join(roads)})(_link)?$"]({b});'
    return q + ");out body geom;"


def osm_features(cfg: DictConfig, bounds, crs: str, roads: list[str] | None = None):
    """Rule nodes (osm_id, x, y, rule) and road lines in `crs` within projected `bounds`."""
    from pyproj import Transformer

    from orx.data.osm import run_query

    back = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    x0, y0, x1, y1 = bounds
    lon, lat = back.transform([x0, x0, x1, x1], [y0, y1, y0, y1])
    bbox = (min(lon) - 1e-3, min(lat) - 1e-3, max(lon) + 1e-3, max(lat) + 1e-3)
    resp = run_query(osm_query(bbox, roads), cfg.overpass_url, root(cfg) / "osm")
    fwd = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    nodes, lines = [], []
    for el in resp["elements"]:
        if el["type"] == "node" and (rule := node_rule(el.get("tags", {}), cfg)):
            x, y = fwd.transform(el["lon"], el["lat"])
            nodes.append({"osm_id": int(el["id"]), "x": x, "y": y, "rule": rule})
        elif el["type"] == "way" and len(el.get("geometry", [])) >= 2:
            xs, ys = fwd.transform(
                [p["lon"] for p in el["geometry"]], [p["lat"] for p in el["geometry"]]
            )
            lines.append(shapely.LineString(np.c_[xs, ys]))
    nodes = pd.DataFrame(nodes, columns=["osm_id", "x", "y", "rule"]).drop_duplicates("osm_id")
    return nodes.set_index("osm_id"), lines, resp.get("osm3s", {}).get("timestamp_osm_base", "")


# Selection


def _pick_nodes(nodes, rule, n, seed, salt, take) -> int:
    got = 0
    cand = nodes[nodes.rule == rule]
    for oid in seeded_order(cand.index, seed, salt):
        if got == n:
            break
        got += take(rule, float(cand.at[oid, "x"]), float(cand.at[oid, "y"]), str(oid))
    return got


def select_nl(cfg: DictConfig) -> pd.DataFrame:
    from orx.data import nl as nld
    from orx.data.nl_labels import label_path

    ncfg = nld.load_cfg()
    bpx, g, px, seed = int(ncfg.block_px), float(cfg.gsd_m), int(cfg.tile_px), int(cfg.seed)
    if abs(g - ncfg.gsd_m) > 1e-9:
        raise ValueError("the gold tiles and the Dutch blocks need the same GSD")
    region = cfg.nl.region
    man = pd.read_csv(nld.root(ncfg) / ncfg.manifest)
    test = man[(man.region == region) & (man.split == "test")]
    kept = {(int(r.bx), int(r.by)): r.block for r in test.itertuples()}
    nodes, _, osm_base = osm_features(cfg, nld.region_bounds(ncfg, region), ncfg.crs)
    taken, rows = Taken(px), []

    def surface_frac(block, col0, row0):
        with rasterio.open(label_path(ncfg, region, block)) as src:
            return float((src.read(1, window=Window(col0, row0, px, px)) == 1).mean())

    def take(rule, x, y, source, ij=None):
        i, j = ij or tile_index(x, y, g, px)
        b = nl_block(i, j, px, bpx)
        if b is None or b not in kept or not taken.free(i, j):
            return False
        col0, row0 = i - b[0] * bpx, (b[1] + 1) * bpx - j
        frac = surface_frac(kept[b], col0, row0)
        if rule == "random" and frac < cfg.nl.min_surface_frac:
            return False
        taken.add(i, j)
        rows.append(
            {"country": "nl", "rule": rule, "source": source, "crs": ncfg.crs, "i": i, "j": j,
             "x0": i * g, "y1": j * g, "sheet": f"{region}/{kept[b]}", "col0": col0, "row0": row0,
             "surface_frac": frac, "osm_base": osm_base}
        )  # fmt: skip
        return True

    for rule in ("crossing", "signal"):
        n = int(cfg.nl.counts[rule])
        if _pick_nodes(nodes, rule, n, seed, f"nl/{rule}", take) < n:
            raise RuntimeError(f"too few {rule} candidates in {region}")
    rng = np.random.default_rng([seed, 1])
    blocks, n, got = sorted(kept), int(cfg.nl.counts.random), 0
    for _ in range(100_000):
        if got == n:
            break
        bx, by = blocks[rng.integers(len(blocks))]
        c, r = rng.integers(0, bpx - px + 1, size=2)
        got += take("random", 0.0, 0.0, "", (bx * bpx + int(c), (by + 1) * bpx - int(r)))
    if got < n:
        raise RuntimeError(f"too few random tiles in {region}")
    return pd.DataFrame(rows)


def stac_sheets(cfg: DictConfig, bbox: tuple[float, float, float, float]) -> dict:
    """Latest SWISSIMAGE 10 cm item per sheet in a WGS84 box: id, date, URL, and checksum."""
    from orx.data.download import http_session

    sess, out = http_session(1), {}
    url = f"{cfg.ch.stac}?bbox={','.join(f'{v:.6f}' for v in bbox)}&limit=100"
    while url:
        r = sess.get(url, timeout=120)
        r.raise_for_status()
        page = r.json()
        for f in page["features"]:
            e, n = (int(v) for v in f["id"].rsplit("_", 1)[1].split("-"))
            asset = next(a for k, a in f["assets"].items() if k.endswith("_0.1_2056.tif"))
            item = {"item": f["id"], "date": f["properties"]["datetime"][:10],
                    "href": asset["href"], "checksum": asset.get("file:checksum", "")}  # fmt: skip
            if (e, n) not in out or item["date"] > out[(e, n)]["date"]:
                out[(e, n)] = item
        url = next((lk["href"] for lk in page.get("links", []) if lk["rel"] == "next"), None)
    return out


def select_ch(cfg: DictConfig) -> pd.DataFrame:
    from pyproj import Transformer

    c = cfg.ch
    g, px, seed, side = float(cfg.gsd_m), int(cfg.tile_px), int(cfg.seed), float(c.side_m)
    aoi = (
        c.center[0] - side / 2,
        c.center[1] - side / 2,
        c.center[0] + side / 2,
        c.center[1] + side / 2,
    )
    nodes, lines, osm_base = osm_features(cfg, aoi, c.crs, list(c.road_classes))
    back = Transformer.from_crs(c.crs, "EPSG:4326", always_xy=True)
    lon, lat = back.transform([aoi[0], aoi[2]], [aoi[1], aoi[3]])
    sheets = stac_sheets(cfg, (lon[0], lat[0], lon[1], lat[1]))
    taken, rows = Taken(px), []

    def take(rule, x, y, source):
        i, j = tile_index(x, y, g, px)
        x0, y0, x1, y1 = tile_bounds(i, j, g, px)
        s = ch_sheet(i, j, px, g, c.sheet_m)
        inside = aoi[0] <= x0 and x1 <= aoi[2] and aoi[1] <= y0 and y1 <= aoi[3]
        if s is None or s not in sheets or not inside or not taken.free(i, j):
            return False
        taken.add(i, j)
        rows.append(
            {"country": "ch", "rule": rule, "source": source, "crs": c.crs, "i": i, "j": j,
             "x0": x0, "y1": y1, "sheet": sheets[s]["item"], "date": sheets[s]["date"],
             "href": sheets[s]["href"], "checksum": sheets[s]["checksum"], "osm_base": osm_base}
        )  # fmt: skip
        return True

    for rule in ("crossing", "signal"):
        n = int(c.counts[rule])
        if _pick_nodes(nodes, rule, n, seed, f"ch/{rule}", take) < n:
            raise RuntimeError(f"too few {rule} candidates in {c.name}")
    box = shapely.box(*aoi)
    parts = [
        p for ln in lines for p in getattr(ln.intersection(box), "geoms", [ln.intersection(box)])
    ]
    parts = [p for p in parts if isinstance(p, shapely.LineString) and p.length > 0]
    cum = np.cumsum([p.length for p in parts])
    rng = np.random.default_rng([seed, 2])
    n, got = int(c.counts.random), 0
    for _ in range(100_000):
        if got == n:
            break
        d = rng.uniform(0, cum[-1])
        k = int(np.searchsorted(cum, d, side="right"))
        pt = parts[k].interpolate(d - (cum[k - 1] if k else 0.0))
        got += take("random", pt.x, pt.y, "")
    if got < n:
        raise RuntimeError(f"too few random tiles in {c.name}")
    return pd.DataFrame(rows)


def image_path(cfg: DictConfig, tile: str) -> Path:
    return root(cfg) / "images" / f"{tile}.tif"


def _write_tif(path: Path, arr: np.ndarray, crs: str, x0: float, y1: float, gsd: float, names=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    profile = {"driver": "GTiff", "width": arr.shape[2], "height": arr.shape[1],
               "count": arr.shape[0], "dtype": "uint8", "crs": crs, "compress": "deflate",
               "transform": from_origin(x0, y1, gsd, gsd), "tiled": True}  # fmt: skip
    with rasterio.open(tmp, "w", **profile) as dst:
        dst.write(arr)
        if names:
            dst.descriptions = names
    tmp.replace(path)


def fetch_image(cfg: DictConfig, t: dict) -> None:
    """Write the RGB tile as a GeoTIFF: a crop of the Dutch block or the resampled Swiss window."""
    g, px = float(cfg.gsd_m), int(cfg.tile_px)
    if t["country"] == "nl":
        from orx.data import nl as nld

        region, block = t["sheet"].split("/")
        img = cv2.imread(str(nld.image_path(nld.load_cfg(), region, block)), cv2.IMREAD_COLOR_RGB)
        r0, c0 = int(t["row0"]), int(t["col0"])
        arr = img[r0 : r0 + px, c0 : c0 + px].transpose(2, 0, 1)
    else:
        arr = np.zeros((3, px, px), np.uint8)
        env = {"GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR", "GDAL_HTTP_MAX_RETRY": "5",
               "GDAL_HTTP_RETRY_DELAY": "5"}  # fmt: skip
        to = from_origin(t["x0"], t["y1"], g, g)
        with rasterio.Env(**env), rasterio.open(t["href"]) as src:
            reproject(
                rasterio.band(src, [1, 2, 3]),
                arr,
                dst_transform=to,
                dst_crs=t["crs"],
                resampling=Resampling.average,
            )
    _write_tif(image_path(cfg, t["tile"]), np.ascontiguousarray(arr), t["crs"], t["x0"], t["y1"], g)


def select(cfg: DictConfig, force: bool = False) -> pd.DataFrame:
    """Tiles of T1 with the second annotator's subset; images are fetched once."""
    path = root(cfg) / "tiles.csv"
    if path.is_file() and not force:
        tiles = pd.read_csv(path)
    else:
        parts = []
        for frame in (select_nl(cfg), select_ch(cfg)):
            frame["k"] = frame.groupby("rule").cumcount()
            frame["tile"] = frame.country + "_" + frame.rule + "_" + frame.k.map("{:02d}".format)
            parts.append(frame.drop(columns="k"))
        tiles = pd.concat(parts, ignore_index=True)
        counts = {"nl": dict(cfg.nl.counts), "ch": dict(cfg.ch.counts)}
        second = []
        for (country, rule), n in second_counts(counts, int(cfg.second)).items():
            group = tiles.tile[(tiles.country == country) & (tiles.rule == rule)]
            second += seeded_order(group, int(cfg.seed), "second")[:n]
        tiles["second"] = tiles.tile.isin(second)
        path.parent.mkdir(parents=True, exist_ok=True)
        tiles.to_csv(path, index=False)
    for t in tiles.to_dict("records"):
        if force or not image_path(cfg, t["tile"]).is_file():
            fetch_image(cfg, t)
    out = results_dir() / "gold" / "tiles.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    tiles.to_csv(out, index=False, lineterminator="\n")
    return tiles


# Label Studio


def label_config() -> str:
    def labels(d):
        return "".join(f'\n    <Label value="{k}" background="{v}"/>' for k, v in d.items())

    return (
        "<View>\n"
        '  <Image name="image" value="$image" zoom="true" zoomControl="true"'
        ' brightnessControl="true" contrastControl="true"/>\n'
        f'  <PolygonLabels name="area" toName="image" strokeWidth="1" opacity="0.25">'
        f"{labels(AREA_LABELS)}\n  </PolygonLabels>\n"
        f'  <VectorLabels name="paint" toName="image" closable="false" strokeWidth="2">'
        f"{labels(PATH_LABELS)}\n  </VectorLabels>\n"
        '  <TextArea name="note" toName="image" placeholder="note (optional)"'
        ' editable="true" maxSubmissions="1"/>\n'
        "</View>\n"
    )


def serve(cfg: DictConfig, annotator: str = "annotator1") -> int:
    """Run Label Studio with uvx until it stops. It listens on this machine only, and error
    reports to Sentry and usage analytics are off. sentry-sdk 3 removed an option that Label
    Studio 1.23.2 passes (HumanSignal/label-studio issue 10100), so sentry-sdk stays below 3."""
    import os
    import shutil
    import subprocess

    ls = cfg.label_studio
    uvx = shutil.which("uvx")
    if uvx is None:
        raise SystemExit("uvx not found; install uv from https://docs.astral.sh/uv/")
    data = root(cfg) / "label_studio" / annotator  # one instance per annotator
    data.mkdir(parents=True, exist_ok=True)
    # `uv run` exports the project's interpreter (PYTHONHOME on Windows), which would break the
    # separate Python of Label Studio.
    drop = {"PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV", "UV_INTERNAL__PYTHONHOME"}
    drop.add("UV_RUN_RECURSION_DEPTH")
    env = {k: v for k, v in os.environ.items() if k.upper() not in drop}
    env.update({"SENTRY_DSN": "", "FRONTEND_SENTRY_DSN": "", "COLLECT_ANALYTICS": "false"})
    cmd = [uvx, "--python", str(ls.python), "--from", f"label-studio=={ls.version}", "--with",
           "sentry-sdk<3", "label-studio", "start", "-b", "--internal-host", "127.0.0.1",
           "--port", str(ls.port), "--data-dir", str(data)]  # fmt: skip
    print(f"Label Studio: http://localhost:{ls.port} (stop with Ctrl+C)", flush=True)
    return subprocess.call(cmd, env=env)


def ls_result(i: int, label: str, kind: str, geom, px: int) -> dict:
    """One Label Studio region from a geometry in pixel coordinates (x right, y down)."""

    def pct(c):
        return [round(100 * c[0] / px, 4), round(100 * c[1] / px, 4)]

    base = {"id": f"g{i}", "to_name": "image", "original_width": px, "original_height": px,
            "image_rotation": 0}  # fmt: skip
    if kind == "area":
        pts = [pct(c) for c in list(geom.exterior.coords)[:-1]]
        value = {"points": pts, "polygonlabels": [label]}
        return {**base, "from_name": "area", "type": "polygonlabels", "value": value}
    verts, prev = [], None
    for k, c in enumerate(geom.coords):
        x, y = pct(c)
        verts.append({"id": f"g{i}v{k}", "x": x, "y": y, "prevPointId": prev, "isBezier": False})
        prev = f"g{i}v{k}"
    value = {"vertices": verts, "closed": False, "vectorlabels": [label]}
    return {**base, "from_name": "paint", "type": "vectorlabels", "value": value}


def _path_order(verts: list[dict]) -> list[dict]:
    """Vertices along the path by their `prevPointId` links; list order for branched paths."""
    nxt: dict = {}
    for p in verts:
        nxt.setdefault(p.get("prevPointId"), []).append(p)
    if len(nxt.get(None, [])) != 1 or any(len(v) > 1 for v in nxt.values()):
        return verts
    out, cur = [], nxt[None][0]
    while cur is not None and len(out) < len(verts):
        out.append(cur)
        cur = (nxt.get(cur["id"]) or [None])[0]
    return out if len(out) == len(verts) else verts


def parse_result(result: list[dict], px: int) -> list[tuple[str, str, shapely.Geometry]]:
    """(label, kind, geometry in pixels) of every polygon and path of a Label Studio result."""
    out = []
    for r in result:
        v, s = r.get("value", {}), px / 100
        if r.get("type") == "polygonlabels" and len(v.get("points", [])) >= 3:
            poly = shapely.make_valid(shapely.Polygon([(x * s, y * s) for x, y in v["points"]]))
            out.append((v["polygonlabels"][0], "area", poly))
        elif r.get("type") == "vectorlabels" and len(v.get("vertices", [])) >= 2:
            pts = [(p["x"] * s, p["y"] * s) for p in _path_order(v["vertices"])]
            label = v["vectorlabels"][0]
            if v.get("closed") and len(pts) >= 3:
                out.append((label, "area", shapely.make_valid(shapely.Polygon(pts))))
            else:
                out.append((label, "path", shapely.LineString(pts)))
    return out


def _parts(geom, kind: str) -> list:
    """Single polygons or lines of a clipped geometry."""
    want = shapely.Polygon if kind == "area" else shapely.LineString
    geoms = getattr(geom, "geoms", [geom])
    return [
        p for g in geoms for p in getattr(g, "geoms", [g]) if isinstance(p, want) and not p.is_empty
    ]


def prelabels(cfg: DictConfig, t: dict) -> list[tuple[str, str, shapely.Geometry]]:
    """Pre-annotation of a Dutch tile from the automatic labels: the carriageway of the label
    raster as polygons with holes as `not surface`, and the GDR markings by type."""
    from orx.data import nl as nld
    from orx.data.nl_labels import (
        DEFAULTS,
        _built_after,
        _clip,
        _types,
        area_spec,
        arrow_box,
        label_path,
        line_spec,
        point_spec,
        region_vectors,
    )  # fmt: skip

    g, px = float(cfg.gsd_m), int(cfg.tile_px)
    region, block = t["sheet"].split("/")
    with rasterio.open(label_path(nld.load_cfg(), region, block)) as src:
        l0 = src.read(1, window=Window(int(t["col0"]), int(t["row0"]), px, px))
    out = []
    surf = (l0 == 1).astype(np.uint8)
    for geom, _ in shapes(surf, mask=surf > 0, transform=Affine.identity()):
        poly = shape(geom).simplify(1.0)
        for p in _parts(poly, "area"):
            out.append(("surface", "area", shapely.Polygon(p.exterior)))
            out += [("not surface", "area", shapely.Polygon(h)) for h in p.interiors]
    x0, y1, lab, tol = float(t["x0"]), float(t["y1"]), DEFAULTS, DEFAULTS["tol_m"]
    box = shapely.box(x0, y1 - px * g, x0 + px * g, y1)
    v = region_vectors(region)
    world = []
    lines = _clip(v["gdr_line"], box)
    for geom, typ, late in zip(
        lines.geometry, _types(lines), _built_after(lines, lab["built_after"]), strict=True
    ):
        s = line_spec(typ, lab)
        if late:
            continue
        if s["layer"] == 1:
            world.append(("line" if s["width"] <= 0.2 else "wide line", "path", geom))
        elif s["layer"] == 3:
            world.append(("give way" if typ.startswith("Driehoek") else "stop line", "path", geom))
        else:
            world.append(("other marking", "area", geom.buffer(s["width"] / 2 + tol)))
    areas = _clip(v["gdr_area"], box)
    for geom, typ, late in zip(
        areas.geometry, _types(areas), _built_after(areas, lab["built_after"]), strict=True
    ):
        if not late:
            label = "crossing" if area_spec(typ) == 2 else "other marking"
            world.append((label, "area", geom if label == "crossing" else geom.buffer(tol)))
    pts = _clip(v["gdr_point"], box)
    rot = pts["rotatie"] if "rotatie" in pts else pd.Series([np.nan] * len(pts))
    for geom, typ, r, late in zip(
        pts.geometry, _types(pts), rot, _built_after(pts, lab["built_after"]), strict=True
    ):
        s = point_spec(typ, lab)
        if s is None or late:
            continue
        if s["kind"] == "arrow" and pd.notna(r):
            world.append(
                ("arrow", "area", arrow_box(geom.x, geom.y, float(r), s["length"], s["width"]))
            )
        else:
            world.append(("other marking", "area", geom.buffer(s.get("radius", 2.0))))
    tile = shapely.box(0, 0, px, px)
    for label, kind, geom in world:
        geom = affine_transform(geom, [1 / g, 0, 0, -1 / g, -x0 / g, y1 / g])
        for p in _parts(geom.intersection(tile), kind):
            out.append((label, kind, shapely.Polygon(p.exterior) if kind == "area" else p))
    return out


def read_image(cfg: DictConfig, tile: str) -> np.ndarray:
    with rasterio.open(image_path(cfg, tile)) as src:
        return np.ascontiguousarray(src.read().transpose(1, 2, 0))


def tasks(cfg: DictConfig, force: bool = False) -> list[Path]:
    """Label Studio files: the labeling config and one task file per annotator. Tasks follow a
    seeded order, and the Dutch tasks carry the pre-annotations as predictions."""
    tiles = select(cfg).set_index("tile")
    out_dir = root(cfg) / "label_studio"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "label_config.xml").write_text(label_config(), encoding="utf-8")
    paths = [out_dir / "label_config.xml"]
    subsets = {"annotator1": tiles.index, "annotator2": tiles.index[tiles.second]}
    for name, subset in subsets.items():
        path = out_dir / f"tasks_{name}.json"
        paths.append(path)
        if path.is_file() and not force:
            continue
        items = []
        for tile in seeded_order(subset, int(cfg.seed), f"tasks/{name}"):
            t = {"tile": tile, **tiles.loc[tile].to_dict()}
            png = cv2.imencode(".png", cv2.cvtColor(read_image(cfg, tile), cv2.COLOR_RGB2BGR))[1]
            task = {"data": {"image": "data:image/png;base64," + base64.b64encode(png).decode(),
                             "tile": tile}}  # fmt: skip
            if t["country"] == "nl":
                px = int(cfg.tile_px)
                result = [ls_result(k, *p, px) for k, p in enumerate(prelabels(cfg, t))]
                task["predictions"] = [{"model_version": "automatic labels", "result": result}]
            items.append(task)
        path.write_text(json.dumps(items), encoding="utf-8")
    return paths


# Label rasters


def rasterize_tile(items, img: np.ndarray, cfg: DictConfig) -> np.ndarray:
    """Five-band label stack (5, px, px) of one annotated tile."""
    from orx.data.nl_labels import DEFAULTS, refine, tophat

    px, g, tol = img.shape[0], float(cfg.gsd_m), DEFAULTS["tol_m"]

    def burn(geoms) -> np.ndarray:
        geoms = [x for x in geoms if not x.is_empty]
        if not geoms:
            return np.zeros((px, px), bool)
        shp = ((x, 1) for x in geoms)
        return rasterize(shp, out_shape=(px, px), transform=Affine.identity(), dtype="uint8") > 0

    def areas(*labels):
        geoms = [geom for lab, kind, geom in items if lab in labels and kind == "area"]
        return burn([p for geom in geoms for p in _parts(geom, "area")])

    def corridor(*labels):
        w = cfg.widths_m
        return burn(
            [geom.buffer((w[lab] / 2 + tol) / g, cap_style="flat")
             for lab, kind, geom in items if lab in labels and kind == "path"]
        )  # fmt: skip

    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    out = np.zeros((5, px, px), np.uint8)
    out[0] = areas("surface") & ~areas("not surface")
    out[2] = areas("crossing")
    corr = {1: corridor(*LINE_PATHS), 3: corridor(*STOP_PATHS), 4: areas("arrow")}
    for k, layer in ((1, "line"), (3, "stop"), (4, "arrow")):
        th = tophat(gray, DEFAULTS["tophat_px"][layer])
        out[k] = refine(th, corr[k], DEFAULTS["min_contrast"])[0]
    other = areas("other marking")
    for k in (1, 2, 3, 4):
        out[k][other & (out[k] == 0)] = IGNORE
    return out


def review_image(img: np.ndarray, stack: np.ndarray) -> np.ndarray:
    """The tile beside an overlay of the layers, upscaled twice for checking by eye."""
    colors = {
        0: (0, 119, 187),
        2: (238, 119, 51),
        1: (51, 187, 238),
        3: (221, 170, 51),
        4: (238, 51, 119),
    }
    over = img.astype(np.float32)
    for k, a in ((0, 0.35), (2, 0.45)):
        m = stack[k] == 1
        over[m] = (1 - a) * over[m] + a * np.array(colors[k])
    for k in (1, 3, 4):
        over[stack[k] == 1] = colors[k]
    unknown = (stack[1:] == IGNORE).any(0)
    over[unknown] = 0.5 * over[unknown] + 0.5 * 128
    both = np.concatenate([img, over.astype(np.uint8)], axis=1)
    return cv2.resize(both, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)


def labels(cfg: DictConfig, export: Path, annotator: str) -> pd.DataFrame:
    """Label rasters and review images of one annotator from a Label Studio JSON export. Each task
    uses its latest submitted annotation."""
    tiles = pd.read_csv(root(cfg) / "tiles.csv").set_index("tile")
    px, rows, vectors = int(cfg.tile_px), [], []
    for task in json.loads(Path(export).read_text(encoding="utf-8")):
        tile = task["data"]["tile"]
        anns = [a for a in task.get("annotations", []) if not a.get("was_cancelled")]
        if not anns:
            continue
        ann = max(anns, key=lambda a: a.get("updated_at") or a.get("created_at") or "")
        items = parse_result(ann["result"], px)
        vectors += [(tile, lab, kind, geom.wkt) for lab, kind, geom in items]
        img = read_image(cfg, tile)
        stack = rasterize_tile(items, img, cfg)
        t = tiles.loc[tile]
        path = root(cfg) / "labels" / annotator / f"{tile}.tif"
        _write_tif(path, stack, t.crs, float(t.x0), float(t.y1), float(cfg.gsd_m), LAYERS)
        review = root(cfg) / "review" / annotator / f"{tile}.jpg"
        review.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(review), cv2.cvtColor(review_image(img, stack), cv2.COLOR_RGB2BGR))
        note = next(
            (r["value"]["text"][0] for r in ann["result"] if r.get("type") == "textarea"), ""
        )
        row = {"tile": tile, "annotator": annotator, "regions": len(items), "note": note}
        for k, name in enumerate(LAYERS):
            row[f"{name}_pos"] = int((stack[k] == 1).sum())
            row[f"{name}_ign"] = int((stack[k] == IGNORE).sum())
        rows.append(row)
    table = pd.DataFrame(rows).sort_values("tile")
    out = results_dir() / "gold" / f"labels_{annotator}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False, lineterminator="\n")
    vec = pd.DataFrame(vectors, columns=["tile", "label", "kind", "wkt"])
    vec.to_csv(root(cfg) / f"vectors_{annotator}.csv", index=False, lineterminator="\n")
    write_manifest(cfg, annotator)
    return table


def write_manifest(cfg: DictConfig, annotator: str) -> Path:
    """`manifest_<annotator>.csv` in the gold root: every tile with a label raster of the
    annotator, with the country (`nl` or `ch`) as the split."""
    rows = [
        {
            "id": t.tile,
            "image": f"images/{t.tile}.tif",
            "mask": f"labels/{annotator}/{t.tile}.tif",
            "split": t.country,
            "rule": t.rule,
        }
        for t in pd.read_csv(root(cfg) / "tiles.csv").itertuples()
        if (root(cfg) / "labels" / annotator / f"{t.tile}.tif").is_file()
    ]
    path = root(cfg) / f"manifest_{annotator}.csv"
    columns = ["id", "image", "mask", "split", "rule"]
    pd.DataFrame(rows, columns=columns).to_csv(path, index=False, lineterminator="\n")
    return path


def agreement_table(pairs: list[tuple[np.ndarray, np.ndarray]]) -> pd.DataFrame:
    """Pixel IoU and Cohen's kappa per layer, pooled over tiles; unknown pixels of either
    annotator are left out."""
    from statsmodels.stats.inter_rater import cohens_kappa

    rows = []
    for k, name in enumerate(LAYERS):
        a = np.concatenate([p[0][k].ravel() for p in pairs])
        b = np.concatenate([p[1][k].ravel() for p in pairs])
        keep = (a != IGNORE) & (b != IGNORE)
        a, b = a[keep] == 1, b[keep] == 1
        table = np.array([[np.sum(~a & ~b), np.sum(~a & b)], [np.sum(a & ~b), np.sum(a & b)]])
        union = int(np.sum(a | b))
        kappa = float(cohens_kappa(table).kappa) if a.any() or b.any() else np.nan
        rows.append({"layer": name, "pixels": int(keep.sum()), "pos_a": int(a.sum()),
                     "pos_b": int(b.sum()), "iou": np.sum(a & b) / union if union else np.nan,
                     "kappa": kappa})  # fmt: skip
    return pd.DataFrame(rows)


def agreement(
    cfg: DictConfig, first: str = "annotator1", second: str = "annotator2"
) -> pd.DataFrame:
    """Agreement of the two annotators on the second annotator's tiles, overall and by country."""
    tiles = pd.read_csv(root(cfg) / "tiles.csv")
    tiles = tiles[tiles.second]
    parts = []
    for country, group in [("all", tiles), *tiles.groupby("country")]:
        pairs = []
        for tile in group.tile:
            paths = [root(cfg) / "labels" / a / f"{tile}.tif" for a in (first, second)]
            if all(p.is_file() for p in paths):
                arrays = []
                for p in paths:
                    with rasterio.open(p) as src:
                        arrays.append(src.read())
                pairs.append(tuple(arrays))
        if pairs:
            parts.append(agreement_table(pairs).assign(country=country, tiles=len(pairs)))
    table = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    out = results_dir() / "gold" / "agreement.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False, lineterminator="\n")
    return table
