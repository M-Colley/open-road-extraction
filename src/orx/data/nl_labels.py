"""Track B labels: a five-layer stack per block from BGT road surfaces and Rijkswaterstaat markings.

Layers: L0 drivable surface, L1 lane lines, L2 crossings, L3 stop and give-way lines, L4 arrows and
symbols. Each band holds 0, 1, or 255 (no label). L0 is the carriageway seen from above (BGT
`wegdeel` with a carriageway function at the highest level). L2 is the crossing area. L1, L3, and
L4 are the visible paint: GDR gives each marking a corridor, and the paint inside the corridor is
the white top-hat response above an Otsu threshold. Marking layers are known (0 outside paint) off
paved ground, on road parts that Rijkswaterstaat holds in BGT, and inside GDR crossing areas and
marking corridors, and unknown (255) on other paved ground. Paint on Rijkswaterstaat road parts
that no GDR object explains is unknown as well.

For each block, the shift analysis finds the offset of the BGT and GDR rasters that maximizes their
normalized cross-correlation with an image response: the gradient magnitude for the surface edges
and the white top-hat for the markings. `shift_summary` compares each block's offset with the
median of its neighbours. On the 2026 data the offsets were not spatially coherent, so
`shift.apply` is false and the labels use the registered geometry (docs/data_card.md).

`run` also writes the manifest. The blocks of the test region form the test split. Validation takes
`split.val_frac` of the 3 x 3 block groups of each training region by a seeded hash. Blocks with
less carriageway than `split.min_surface_frac` are left out of every split.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2
import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely
from omegaconf import DictConfig
from rasterio.features import rasterize
from rasterio.transform import from_origin
from skimage.filters import threshold_otsu

from orx.data.nl import all_blocks, image_path, load_cfg, root

log = logging.getLogger(__name__)
LAYERS = ("surface", "line", "crossing", "stop", "arrow")
IGNORE = 255
DRIVABLE = {
    "rijbaan lokale weg",
    "rijbaan regionale weg",
    "rijbaan autoweg",
    "rijbaan autosnelweg",
    "OV-baan",
    "overweg",
    "woonerf",
}
PAVED_TERRAIN = {"erf", "gesloten verharding", "open verharding", "half verhard"}
RWS = "L0002"  # BGT source holder code of Rijkswaterstaat
# BGT surfaces painted by level; objects above a road hide it.
SURFACES = (
    "wegdeel",
    "ondersteunendwegdeel",
    "overbruggingsdeel",
    "pand",
    "overigbouwwerk",
    "kunstwerkdeel_vlak",
)
# Defaults of the label step. A config may override them under `labels`.
DEFAULTS = {
    "version": 3,  # raise when the labelling code changes, so cached blocks are relabelled
    "tol_m": 0.2,  # corridor margin on each side of a marking
    "min_contrast": 20.0,  # lowest top-hat threshold in grey values
    "tophat_px": {"line": 6, "stop": 8, "arrow": 12},  # structuring element radius per layer
    "paved_margin_m": 1.0,  # paved ground grows by this margin before the marking layers are known
    "built_after": "2026-04-30",  # GDR markings laid after this date are ignored
    "default_width_m": 0.15,
    "symbol_radius_m": 2.0,
    "unexplained_contrast": 40.0,  # top-hat level of unexplained paint in blocks without GDR lines
    "unexplained_dilate_px": 2,  # unexplained paint grows by this many pixels
    "arrow_width_m": {"straight": 1.4, "turn": 2.2},
    "shift": {
        "apply": False,  # estimate and report only; see shift_summary
        "radius_px": 25,
        "correct_px": 2,
        "min_ncc": 0.1,
        "min_pixels": 2000,
    },
}


# GDR marking types


def _num(s: str) -> float:
    return float(s.replace(",", "."))


def line_spec(t: str, cfg: dict) -> dict:
    """Layer, width, and role of a GDR line marking type."""
    t = (t or "").strip()
    w0 = cfg["default_width_m"]
    if m := re.match(r"Onond\.?\s*(\d+)\s*cm", t):
        return {"layer": 1, "width": int(m[1]) / 100}
    if t.startswith("Doorgetrokken"):
        return {"layer": 1, "width": w0}
    if m := re.match(r"\d+\s*-\s*\d+\s+(\d+)\s*cm", t):
        return {"layer": 1, "width": int(m[1]) / 100}
    if t.startswith("Onderbroken"):
        return {"layer": 1, "width": w0}
    if m := re.match(r"Blokstreep\s*(\d+,\d+)/(\d+,\d+)", t):
        return {"layer": 1, "width": _num(m[1])}
    if t.startswith("Blokstreep"):
        return {"layer": 1, "width": 0.30}
    if m := re.match(r"Stopstreep\s*(\d+)\s*cm", t):
        return {"layer": 3, "width": int(m[1]) / 100}
    if t.startswith("Stopstreep"):
        return {"layer": 3, "width": 0.30}
    if m := re.match(r"Driehoek\w*\s*(\d+,\d+)/(\d+,\d+)", t):
        return {"layer": 3, "width": 2 * _num(m[2])}  # band of the triangle height on both sides
    if t.startswith("Driehoek"):
        return {"layer": 3, "width": 1.4}
    return {"layer": None, "width": 1.0}  # calibration lines, green lines, not yet surveyed, ...


CROSSING_AREAS = ("Voetgangersoversteekplaats", "Oversteekplaats", "F.O.P.", "V.O.P.")


def area_spec(t: str) -> int | None:
    return 2 if (t or "").startswith(CROSSING_AREAS) else None


def point_spec(t: str, cfg: dict) -> dict | None:
    """Region of a GDR point marking: an arrow rectangle from the tail along the bearing, a disc
    to ignore, or None to skip."""
    t = (t or "").strip()
    if t.startswith("Wegdekreflector"):
        return None
    arrow = t.startswith(("Pijl", "Voorsorteerpijl", "Verdrijfpijl", "Spookpijl"))
    if arrow or t.startswith("Voorwaarschuwingsdriehoek"):
        m = re.search(r"(\d+,\d+)\s*m", t)
        length = _num(m[1]) if m else 5.0
        turn = any(k in t for k in ("links", "rechts")) and "Spookpijl" not in t
        width = cfg["arrow_width_m"]["turn" if turn else "straight"]
        return {"kind": "arrow", "length": length, "width": width}
    m = re.search(r"\((\d+(?:,\d+)?)\s*m", t)
    radius = max(cfg["symbol_radius_m"], _num(m[1]) / 2 + 0.5) if m else cfg["symbol_radius_m"]
    return {"kind": "symbol", "radius": radius}


def arrow_box(x: float, y: float, bearing_deg: float, length: float, width: float):
    """Rectangle from the tail point along a compass bearing (GDR `rotatie`, clockwise from
    north), padded by 0.5 m at both ends."""
    th = np.radians(bearing_deg)
    ux, uy = np.sin(th), np.cos(th)  # along the arrow
    vx, vy = uy, -ux  # across
    a0, a1, h = -0.5, length + 0.5, width / 2
    corners = ((a0, -1), (a1, -1), (a1, 1), (a0, 1))
    return shapely.Polygon([(x + a * ux + s * h * vx, y + a * uy + s * h * vy) for a, s in corners])


# Vector inputs per region


@lru_cache(maxsize=4)
def region_vectors(region: str) -> dict:
    """BGT surfaces and GDR markings of a region, with spatial indexes."""
    cfg = load_cfg()
    base = root(cfg)
    out = {}
    for coll in cfg.bgt.collections:
        out[coll] = gpd.read_parquet(base / "bgt" / region / f"{coll}.parquet")
    for name in cfg.gdr.layers:
        out[f"gdr_{name}"] = gpd.read_parquet(base / "gdr" / region / f"{name}.parquet")
    for df in out.values():
        df.sindex  # noqa: B018 - build the index once per process
    return out


def _clip(df: gpd.GeoDataFrame, box: shapely.Geometry) -> gpd.GeoDataFrame:
    if df.empty:
        return df
    return df.iloc[df.sindex.query(box, predicate="intersects")]


def _types(df: gpd.GeoDataFrame) -> list[str]:
    """GDR marking types, with "" for a missing type. pandas 3 keeps NaN in `astype(str)`."""
    return df["type"].fillna("").astype(str).tolist() if "type" in df else [""] * len(df)


def _level(df: gpd.GeoDataFrame) -> np.ndarray:
    if "relatieve_hoogteligging" not in df:
        return np.zeros(len(df), dtype=int)
    return df["relatieve_hoogteligging"].fillna(0).astype(int).to_numpy()


def _built_after(df: gpd.GeoDataFrame, date: str) -> np.ndarray:
    """Markings with a known construction date after `date`. GDR fills unknown dates with
    placeholders such as 7777-01-01 and 1899-12-30; dates from 2100 on count as unknown."""
    if "datumaanleg" not in df or df.empty:
        return np.zeros(len(df), dtype=bool)
    ms = pd.to_numeric(df["datumaanleg"], errors="coerce")
    late = (ms > pd.Timestamp(date).value / 1e6) & (ms < pd.Timestamp("2100-01-01").value / 1e6)
    return late.fillna(False).to_numpy()


# Rasters on a padded grid


class Grid:
    """A block grid padded by `pad` pixels on every side."""

    def __init__(self, x0: float, y1: float, px: int, gsd: float, pad: int):
        self.px, self.gsd, self.pad = px, gsd, pad
        self.size = px + 2 * pad
        self.transform = from_origin(x0 - pad * gsd, y1 + pad * gsd, gsd, gsd)

    def burn(self, geoms, value=1, all_touched=False) -> np.ndarray:
        geoms = [g for g in geoms if g is not None and not g.is_empty]
        if not geoms:
            return np.zeros((self.size, self.size), np.uint8)
        return rasterize(
            ((g, value) for g in geoms),
            out_shape=(self.size, self.size),
            transform=self.transform,
            fill=0,
            all_touched=all_touched,
            dtype="uint8",
        )

    def crop(self, a: np.ndarray, dx: int = 0, dy: int = 0) -> np.ndarray:
        """The block window of a padded raster, shifted by (dx, dy) pixels (east, south)."""
        p = self.pad
        return a[p - dy : p - dy + self.px, p - dx : p - dx + self.px]


def best_shift(response: np.ndarray, padded: np.ndarray, grid: Grid, radius: int) -> dict:
    """Shift of a padded label raster that maximizes its NCC with an image response.

    Returns dx, dy (pixels east and south that the labels move), the peak NCC, and whether the
    peak lies inside the search window.
    """
    p = grid.pad
    core = padded[p - radius : p + radius + grid.px, p - radius : p + radius + grid.px]
    img = response.astype(np.float32)
    lab = core.astype(np.float32)
    # matchTemplate slides the image over the larger label window: offset (u, v) puts image pixel
    # (i, j) on label pixel (i + v, j + u), so the labels move by (radius - u, radius - v).
    res = cv2.matchTemplate(lab, img, cv2.TM_CCOEFF_NORMED)
    v, u = np.unravel_index(int(np.nanargmax(res)), res.shape)
    dx, dy = radius - int(u), radius - int(v)
    return {
        "dx": dx,
        "dy": dy,
        "ncc": float(res[v, u]),
        "ncc0": float(res[radius, radius]),
        "inside": bool(0 < u < 2 * radius and 0 < v < 2 * radius),
    }


def tophat(gray: np.ndarray, radius: int) -> np.ndarray:
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    return cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, k)


def refine(th: np.ndarray, corridor: np.ndarray, min_contrast: float) -> tuple[np.ndarray, float]:
    """Paint inside a corridor: top-hat values at or above max(Otsu, min_contrast)."""
    vals = th[corridor]
    if vals.size < 20 or vals.max() == vals.min():
        t = float(min_contrast)
    else:
        t = max(float(threshold_otsu(vals)), float(min_contrast))
    return corridor & (th >= t), t


# One block


def block_labels(row: dict, lab: dict) -> tuple[np.ndarray, dict]:
    """Label stack (5, px, px) of one block and its statistics."""
    cfg = load_cfg()
    gsd, px = cfg.gsd_m, cfg.block_px
    sh = lab["shift"]
    grid = Grid(row["x0"], row["y1"], px, gsd, pad=sh["radius_px"] + 2)
    pad_m = grid.pad * gsd + 2.0
    box = shapely.box(row["x0"] - pad_m, row["y0"] - pad_m, row["x1"] + pad_m, row["y1"] + pad_m)
    v = {k: _clip(df, box) for k, df in region_vectors(row["region"]).items()}
    img = cv2.imread(str(image_path(cfg, row["region"], row["block"])), cv2.IMREAD_COLOR_RGB)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    stats = {"block": row["block"], "region": row["region"]}

    # Surface: paint every surface object by level, highest last; carriageways are 1.
    surf = np.zeros((grid.size, grid.size), np.uint8)  # 0 none, 1 drivable, 2 other, 3 transition
    objs = []
    for coll in SURFACES:
        df = v.get(coll)
        if df is None or df.empty:
            continue
        lev = _level(df)
        func = df["functie"].astype(str).to_numpy() if "functie" in df else np.full(len(df), "")
        for g, lv, f in zip(df.geometry, lev, func, strict=True):
            if lv < 0:
                continue
            code = 2
            if coll == "wegdeel":
                code = 1 if f in DRIVABLE else 3 if f == "transitie" else 2
            objs.append((lv, code, g))
    for lv in sorted({o[0] for o in objs}):
        for code in (2, 3, 1):
            m = grid.burn([g for lvl, c, g in objs if lvl == lv and c == code])
            surf[m > 0] = code
    wd = v["wegdeel"]
    paved_geoms = list(wd.geometry) + list(v["ondersteunendwegdeel"].geometry)
    ob = v.get("onbegroeidterreindeel")
    if ob is not None and not ob.empty and "fysiek_voorkomen" in ob:
        paved_geoms += list(ob.geometry[ob["fysiek_voorkomen"].isin(PAVED_TERRAIN)])
    paved = grid.burn([g.buffer(lab["paved_margin_m"]) for g in paved_geoms])
    rws_geoms = list(wd.geometry[wd["bronhouder"].astype(str) == RWS]) if not wd.empty else []
    rws = grid.burn(rws_geoms)

    # Markings: corridors per layer, crossing areas, and areas to ignore.
    tol = lab["tol_m"]
    corr = {k: [] for k in (1, 3, 4)}  # corridor geometries
    core = []  # marking geometries at their own width, for the shift
    ign, cross = [], []
    lines = v["gdr_line"]
    late = _built_after(lines, lab["built_after"])
    for g, t, lt in zip(lines.geometry, _types(lines), late, strict=True):
        s = line_spec(t, lab)
        if s["layer"] is None or lt:
            ign.append(g.buffer(s["width"] / 2 + tol))
            continue
        corr[s["layer"]].append(g.buffer(s["width"] / 2 + tol, cap_style="flat"))
        core.append(g.buffer(max(s["width"], gsd) / 2, cap_style="flat"))
    areas = v["gdr_area"]
    late = _built_after(areas, lab["built_after"])
    for g, t, lt in zip(areas.geometry, _types(areas), late, strict=True):
        if area_spec(t) == 2 and not lt:
            cross.append(g)
        else:
            ign.append(g.buffer(tol))
    points = v["gdr_point"]
    late = _built_after(points, lab["built_after"])
    rot = points["rotatie"] if "rotatie" in points else pd.Series([0.0] * len(points))
    for g, t, r, lt in zip(points.geometry, _types(points), rot, late, strict=True):
        s = point_spec(t, lab)
        if s is None:
            continue
        if s["kind"] == "arrow" and not lt and pd.notna(r):
            corr[4].append(arrow_box(g.x, g.y, float(r), s["length"], s["width"]))
        else:
            ign.append(g.buffer(s.get("radius", 2.0)))

    # Shifts: BGT against surface edges, GDR against the white top-hat.
    rad = sh["radius_px"]
    blur = cv2.GaussianBlur(gray, (0, 0), 1.0)
    grad = cv2.magnitude(cv2.Sobel(blur, cv2.CV_32F, 1, 0), cv2.Sobel(blur, cv2.CV_32F, 0, 1))
    k3 = np.ones((3, 3), np.uint8)
    edge = cv2.morphologyEx((surf == 1).astype(np.uint8), cv2.MORPH_GRADIENT, k3)
    th_line = tophat(gray, lab["tophat_px"]["line"])
    core_r = grid.burn(core, all_touched=True)
    shifts = {}
    for name, resp, lab_r in (("bgt", grad, edge), ("gdr", th_line, core_r)):
        n = int(grid.crop(lab_r).sum())
        s = {"dx": 0, "dy": 0, "ncc": np.nan, "ncc0": np.nan, "inside": False, "pixels": n}
        if n >= sh["min_pixels"]:
            s.update(best_shift(resp, lab_r, grid, rad))
        s["reliable"] = bool(n >= sh["min_pixels"] and s["inside"] and s["ncc"] >= sh["min_ncc"])
        big = max(abs(s["dx"]), abs(s["dy"])) > sh["correct_px"]
        s["applied"] = bool(sh["apply"] and s["reliable"] and big)
        shifts[name] = s
        stats.update({f"{name}_{k}": val for k, val in s.items()})

    def crop(a, src):
        s = shifts[src]
        return grid.crop(a, s["dx"], s["dy"]) if s["applied"] else grid.crop(a)

    out = np.zeros((5, px, px), np.uint8)
    sf = crop(surf, "bgt")
    out[0] = np.where(sf == 1, 1, np.where(sf == 3, IGNORE, 0))
    known = (crop(paved, "bgt") == 0) | (crop(rws, "bgt") > 0)
    ignore = crop(grid.burn(ign), "gdr") > 0
    cross_r = crop(grid.burn(cross), "gdr") > 0
    corr_r = {k: crop(grid.burn(corr[k]), "gdr") > 0 for k in (1, 3, 4)}
    # GDR inventories every marking around the objects it holds, so the marking layers are known
    # inside its crossing areas and marking corridors as well.
    gdr_known = cross_r | corr_r[1] | corr_r[3] | corr_r[4]
    for k in (1, 2, 3, 4):
        out[k] = np.where(known | gdr_known, 0, IGNORE)
        out[k][ignore] = IGNORE
    out[2][cross_r] = 1
    explained = gdr_known | ignore
    for k, layer in ((1, "line"), (3, "stop"), (4, "arrow")):
        c = corr_r[k]
        th = th_line if layer == "line" else tophat(gray, lab["tophat_px"][layer])
        paint, t = refine(th, c, lab["min_contrast"])
        out[k][c] = 0
        out[k][paint] = 1
        stats[f"thresh_{layer}"] = t
    # Paint on Rijkswaterstaat road parts that no GDR object explains: lines missing from GDR,
    # sign gantries, and glare. The marking layers carry no label there. The threshold is the
    # block's lane-line threshold, or a fixed contrast in blocks without GDR lines.
    t_un = stats["thresh_line"] if corr[1] else lab["unexplained_contrast"]
    unexplained = (crop(rws, "bgt") > 0) & ~explained & (th_line >= t_un)
    d = 2 * lab["unexplained_dilate_px"] + 1
    unexplained = cv2.dilate(unexplained.astype(np.uint8), np.ones((d, d), np.uint8)) > 0
    for k in (1, 2, 3, 4):
        out[k][unexplained & (out[k] == 0)] = IGNORE
    stats["unexplained_px"] = int(unexplained.sum())
    for k, name in enumerate(LAYERS):
        stats[f"{name}_pos"] = int((out[k] == 1).sum())
        stats[f"{name}_ign"] = int((out[k] == IGNORE).sum())
    stats["paved_frac"] = float((crop(paved, "bgt") > 0).mean())
    stats["rws_frac"] = float((crop(rws, "bgt") > 0).mean())
    return out, stats


def label_path(cfg: DictConfig, region: str, block: str) -> Path:
    return root(cfg) / "labels" / region / f"{block}.tif"


def _write(path: Path, stack: np.ndarray, row: dict, gsd: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    profile = {
        "driver": "GTiff",
        "width": stack.shape[2],
        "height": stack.shape[1],
        "count": stack.shape[0],
        "dtype": "uint8",
        "crs": "EPSG:28992",
        "transform": from_origin(row["x0"], row["y1"], gsd, gsd),
        "compress": "deflate",
        "tiled": True,
        "nodata": None,
    }
    with rasterio.open(tmp, "w", **profile) as dst:
        dst.write(stack)
        dst.descriptions = LAYERS
    tmp.replace(path)


def label_settings(cfg: DictConfig) -> dict:
    lab = json.loads(json.dumps(DEFAULTS))
    for k, val in (cfg.get("labels") or {}).items():
        lab[k] = val
    return lab


def _task(args) -> dict:
    row, lab, force = args
    cfg = load_cfg()
    path = label_path(cfg, row["region"], row["block"])
    side = path.with_suffix(".json")
    if path.is_file() and side.is_file() and not force:
        stats = json.loads(side.read_text())
        if stats.get("settings") == lab:
            return stats
    stack, stats = block_labels(row, lab)
    _write(path, stack, row, cfg.gsd_m)
    stats["settings"] = lab
    side.write_text(json.dumps(stats, default=float), newline="\n")
    return stats


def block_groups(blocks: pd.DataFrame, g: int) -> pd.Series:
    """`region/gx/gy` of each block: groups of g x g blocks counted from the first block of each
    region in `blocks`, as in `split_blocks`."""
    by_region = blocks.groupby("region")
    gx = (blocks.bx - by_region.bx.transform("min")) // g
    gy = (blocks.by - by_region.by.transform("min")) // g
    return blocks.region + "/" + gx.astype(str) + "/" + gy.astype(str)


def split_blocks(blocks: pd.DataFrame, cfg: DictConfig) -> pd.Series:
    """train, val, or test for each block (see the module docstring)."""
    sp, g = cfg.split, cfg.split.group_blocks
    out = pd.Series("train", index=blocks.index)
    for region, rows in blocks.groupby("region"):
        if cfg.regions[region].split == "test":
            out[rows.index] = "test"
            continue
        gx, gy = (rows.bx - rows.bx.min()) // g, (rows.by - rows.by.min()) // g
        groups = sorted(
            set(zip(gx, gy, strict=True)),
            key=lambda k: hashlib.sha256(f"{sp.seed}:{region}:{k[0]}:{k[1]}".encode()).hexdigest(),
        )
        val = set(groups[: round(sp.val_frac * len(groups))])
        is_val = np.array([k in val for k in zip(gx, gy, strict=True)])
        out[rows.index[is_val]] = "val"
    return out


def write_manifest(cfg: DictConfig, stats: pd.DataFrame) -> pd.DataFrame:
    """`manifest.csv` under the data root: id, image, mask, split, region, block, bx, by."""
    blocks = all_blocks(cfg).drop(columns="split")
    blocks = blocks.merge(stats[["region", "block", "surface_pos"]], on=["region", "block"])
    blocks["split"] = split_blocks(blocks, cfg)
    blocks = blocks[blocks.surface_pos >= cfg.split.min_surface_frac * cfg.block_px**2]
    base = root(cfg)
    man = pd.DataFrame(
        {
            "id": blocks.region + "/" + blocks.block,
            "image": [
                image_path(cfg, r, b).relative_to(base).as_posix()
                for r, b in zip(blocks.region, blocks.block, strict=True)
            ],
            "mask": [
                label_path(cfg, r, b).relative_to(base).as_posix()
                for r, b in zip(blocks.region, blocks.block, strict=True)
            ],
            "split": blocks.split,
            "region": blocks.region,
            "block": blocks.block,
            "bx": blocks.bx,
            "by": blocks.by,
        }
    )
    man.to_csv(base / cfg.manifest, index=False, lineterminator="\n")
    return man


def shift_summary(stats: pd.DataFrame, gsd: float) -> pd.DataFrame:
    """Per source and region: reliable blocks, median offset, offset size, and the deviation of
    each block's offset from the median offset of its reliable 8-neighbours (at least 3)."""
    d = stats.copy()
    d[["bx", "by"]] = d.block.str.extract(r"b(-?\d+)_(-?\d+)").astype(int)
    rows = []
    for src in ("bgt", "gdr"):
        rel = d[d[f"{src}_reliable"].astype(bool)]
        off = {
            (r, x, y): (dx, dy)
            for r, x, y, dx, dy in zip(
                rel.region, rel.bx, rel.by, rel[f"{src}_dx"], rel[f"{src}_dy"], strict=True
            )
        }
        dev = {}
        for (r, x, y), (dx, dy) in off.items():
            nb = [
                off[(r, x + i, y + j)]
                for i in (-1, 0, 1)
                for j in (-1, 0, 1)
                if (i or j) and (r, x + i, y + j) in off
            ]
            if len(nb) >= 3:
                m = np.median(np.array(nb), axis=0)
                dev[(r, x, y)] = float(np.hypot(dx - m[0], dy - m[1])) * gsd
        for region in [*sorted(d.region.unique()), "all"]:
            sub = rel if region == "all" else rel[rel.region == region]
            here = d.region.notna() if region == "all" else d.region == region
            size = np.hypot(sub[f"{src}_dx"], sub[f"{src}_dy"]) * gsd
            devs = np.array([v for k, v in dev.items() if region in ("all", k[0])])
            rows.append(
                {
                    "source": src,
                    "region": region,
                    "estimated": int((here & d[f"{src}_ncc"].notna()).sum()),
                    "reliable": len(sub),
                    "median_dx_m": float(sub[f"{src}_dx"].median() * gsd) if len(sub) else np.nan,
                    "median_dy_m": float(sub[f"{src}_dy"].median() * gsd) if len(sub) else np.nan,
                    "size_median_m": float(size.median()) if len(sub) else np.nan,
                    "size_p90_m": float(size.quantile(0.9)) if len(sub) else np.nan,
                    "ncc0_median": float(sub[f"{src}_ncc0"].median()) if len(sub) else np.nan,
                    "ncc_gain_median": float((sub[f"{src}_ncc"] - sub[f"{src}_ncc0"]).median())
                    if len(sub)
                    else np.nan,
                    "with_neighbours": len(devs),
                    "neighbour_dev_median_m": float(np.median(devs)) if len(devs) else np.nan,
                }
            )
    return pd.DataFrame(rows)


def _block_windows(args) -> list[dict]:
    """Windows of one block without carriageway and without paved ground of unknown markings."""
    path, image, region, block, px, starts = args
    with rasterio.open(path) as src:
        surface, line = src.read(1), src.read(2)
    free = (surface == 0) & (line != IGNORE)
    return [
        {"image": image, "x": x, "y": y, "region": region, "block": block}
        for y in starts
        for x in starts
        if free[y : y + px, x : x + px].all()
    ]


def background_csv(px: int = 512, workers: int = 8, force: bool = False) -> Path:
    """`backgrounds.csv` under the data root: road-free windows of the training blocks, the
    backgrounds of the synthetic scenes (`orx.data.synth_layers.BackgroundPool`). Windows lie on
    a grid of 4 x 4 start positions per block."""
    cfg = load_cfg()
    base = root(cfg)
    out = base / "backgrounds.csv"
    if out.is_file() and not force:
        return out
    man = pd.read_csv(base / cfg.manifest)
    man = man[man.split == "train"]
    starts = np.linspace(0, cfg.block_px - px, 4).round().astype(int).tolist()
    tasks = [
        (base / m, i, r, b, px, starts)
        for m, i, r, b in zip(man["mask"], man["image"], man.region, man.block, strict=True)
    ]
    with ProcessPoolExecutor(workers) as pool:
        rows = [w for ws in pool.map(_block_windows, tasks, chunksize=8) for w in ws]
    pd.DataFrame(rows).to_csv(out, index=False, lineterminator="\n")
    log.info("background windows: %d", len(rows))
    return out


def _cell_centroids(args) -> list[tuple]:
    """Centroid of the positive pixels of each marking layer in each cell of one block."""
    path, block_id, cell, min_px = args
    with rasterio.open(path) as src:
        stack = src.read()
    out = []
    for k in (1, 2, 3, 4):
        pos = stack[k] == 1
        if pos.sum() < min_px:
            continue
        for y0 in range(0, pos.shape[0], cell):
            for x0 in range(0, pos.shape[1], cell):
                ys, xs = np.nonzero(pos[y0 : y0 + cell, x0 : x0 + cell])
                if len(ys) >= min_px:
                    y, x = y0 + round(float(ys.mean())), x0 + round(float(xs.mean()))
                    out.append((block_id, k, y, x, len(ys)))
    return out


def centroids_csv(workers: int = 8, force: bool = False) -> Path:
    """`centroids.csv` under the data root: for every block and marking layer, the centroid of the
    positive pixels in each cell of `sampling.cell_px` with at least `sampling.min_px` of them.
    Class-uniform sampling (`orx.data.layer_dataset`) centers training crops on these points. The
    sidecar `centroids.json` holds the settings, the label settings, and the manifest hash."""
    cfg = load_cfg()
    base = root(cfg)
    out, side = base / "centroids.csv", base / "centroids.json"
    cell, min_px = int(cfg.sampling.cell_px), int(cfg.sampling.min_px)
    manifest = base / cfg.manifest
    key = {
        "cell_px": cell,
        "min_px": min_px,
        "labels": label_settings(cfg),
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
    }
    if out.is_file() and side.is_file() and not force and json.loads(side.read_text()) == key:
        return out
    man = pd.read_csv(manifest)
    tasks = [(base / m, i, cell, min_px) for m, i in zip(man["mask"], man["id"], strict=True)]
    with ProcessPoolExecutor(workers) as pool:
        rows = [r for rs in pool.map(_cell_centroids, tasks, chunksize=8) for r in rs]
    df = pd.DataFrame(rows, columns=["id", "layer", "y", "x", "pixels"])
    df.to_csv(out, index=False, lineterminator="\n")
    side.write_text(json.dumps(key, indent=1), newline="\n")
    log.info("centroids: %s", df.groupby("layer").size().to_dict())
    return out


def run(regions: list[str] | None = None, workers: int = 8, force: bool = False) -> pd.DataFrame:
    """Label every block of `regions`, write `results/data_nl/blocks.csv`, and, for all regions,
    the manifest. Returns the manifest, or the block statistics for a subset of regions."""
    from orx.paths import results_dir

    cfg = load_cfg()
    lab = label_settings(cfg)
    blocks = all_blocks(cfg, regions)
    tasks = [(r, lab, force) for r in blocks.to_dict("records")]
    with ProcessPoolExecutor(workers) as pool:
        stats = list(pool.map(_task, tasks, chunksize=4))
    df = pd.DataFrame(stats).drop(columns="settings")
    out = results_dir() / "data_nl"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "blocks.csv", index=False, lineterminator="\n", float_format="%.6g")
    if regions and set(regions) != set(cfg.regions):
        return df
    shift_summary(df, cfg.gsd_m).to_csv(
        out / "shifts.csv", index=False, lineterminator="\n", float_format="%.4g"
    )
    man = write_manifest(cfg, df)
    log.info("manifest: %s", man.groupby(["region", "split"]).size().to_dict())
    centroids_csv(workers, force)
    # Loss weights of the Track B experiments (configs/exp/_b.yaml) come from this table.
    from orx.layer_metrics import frequency_table

    train = [root(cfg) / m for m in man.loc[man.split == "train", "mask"]]
    freq = frequency_table(train, workers)
    freq.to_csv(out / "frequencies.csv", index=False, lineterminator="\n", float_format="%.6g")
    return man
