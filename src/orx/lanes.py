"""E-B6 (H3d): lane counts and widths at OSM stations (docs/preregistration.md, Phase 5,
subsection "E-B6: lane-level geometry (H3d)").

Stations lie every `spacing_m` along the OSM ways of the drivable classes, inside a T1 tile and at
least `junction_m` from every junction, a node with at least three edges in the graph of these
ways. The lane model measures a station on a boolean surface raster and a set of line polylines.
The carriageway interval is the run of surface along the cross-section (up to `half_length_m` on
each side) that holds the station, or else the nearest run within `search_m`, after gaps below
`close_m` are closed. The line profile gives, per lateral offset, the line length within
`window_m` of it, over the parts of the polylines inside the strip (`strip_m` along the way on
each side) that run within `angle_deg` of the way. Its maxima of at least `min_line_m`, at least
`merge_m` apart and inside the interval, are the boundaries. The gaps of at least `min_lane_m`
between the interval ends and the boundaries are the lanes.

Four sources are measured at the same stations. The reference applies the lane model to L0 of
T1 and the annotated `line` and `wide line` polylines, the layer pipeline to the predicted L0 and
the skeleton paths of the predicted L1 (skan), and the gold layer pipeline to L0 and the skeleton
paths of L1 of the label raster. The OSM pipeline reads the lanes that admit passenger cars or
buses of the SUMO edges that `netconvert --osm-files` builds from the station's way, per
direction the edge nearest to the station.

`orx ablate --matrix e_b6 --stage lanes` writes, per country, the Overpass extract, the netconvert
network, the stations, and the OSM measurements to `data/lanes/<country>/`. Once the labels of T1
exist, it adds the reference and the gold layer measurements there and the layer measurements to
each run (`lanes_<target>_<ckpt>.csv`). Every measurement has instance centroids next to it
(`*_instances.csv`, crossings and stop or give-way lines) and a settings file (`*.json`) that
decides whether it is current. `orx report --matrix e_b6` tests H3d and fills the E-B6 tables of
`docs/report.md`.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from omegaconf import DictConfig, OmegaConf
from pyproj import Transformer
from scipy.signal import find_peaks
from scipy.spatial import cKDTree

from orx.paths import data_dir

log = logging.getLogger(__name__)

DRIVABLE = (
    "motorway",
    "trunk",
    "primary",
    "secondary",
    "tertiary",
    "unclassified",
    "residential",
    "living_street",
    "service",
)
PARAMS = {
    "spacing_m": 5.0,
    "junction_m": 10.0,
    "strip_m": 6.0,
    "half_length_m": 20.0,
    "step_m": 0.05,  # sampling of the cross-section and of the line profile
    "search_m": 5.0,
    "close_m": 0.5,
    "angle_deg": 30.0,
    "window_m": 0.25,
    "min_line_m": 0.6,
    "merge_m": 0.5,
    "min_lane_m": 2.25,
    "margin_m": 0.5,
    "densify_m": 0.1,
}
VERSION = 1  # enters every settings file; raise it when a change alters the measurements
LINE_LABELS = ("line", "wide line")
STOP_LABELS = ("stop line", "give way")
SOURCES = ("osm", "layers", "gold")  # the pipelines compared with the reference
METRICS = ("count_err", "count_acc", "width_err", "carriageway_err")
MEASURE_COLS = ["station", "n", "w", "c", "found", "inside"]
INSTANCE_COLS = ["tile", "kind", "x", "y"]


def params(m: DictConfig | None = None) -> dict:
    """PARAMS with the overrides of a matrix (`lanes.model`)."""
    extra = m.lanes.get("model") if m is not None else None
    extra = OmegaConf.to_container(extra) if extra else {}
    return {**PARAMS, **{k: float(v) for k, v in extra.items()}}


# ---------------------------------------------------------------- OSM


def is_drivable(tags: dict) -> bool:
    hw = tags.get("highway", "")
    return hw in DRIVABLE or (hw.endswith("_link") and hw[: -len("_link")] in DRIVABLE)


def is_oneway(tags: dict) -> bool:
    """One-way by the `oneway` tag, as a roundabout, or as a motorway or motorway link."""
    ow = tags.get("oneway")
    if ow == "no":
        return False
    return (
        ow in ("yes", "true", "1", "-1")
        or tags.get("junction") in ("roundabout", "circular")
        or tags.get("highway") in ("motorway", "motorway_link")
    )


def square_bounds(boxes: list, margin: float) -> tuple[float, float, float, float]:
    """The square around the bounds of `boxes` with `margin` on every side."""
    x0, y0, x1, y1 = shapely.total_bounds(boxes)
    half = max(x1 - x0, y1 - y0) / 2 + margin
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return cx - half, cy - half, cx + half, cy + half


def overpass_elements(bounds, crs: str, url: str, cache: Path) -> list[dict]:
    """Every way with a `highway` tag and its nodes inside `bounds` (in `crs`), cached."""
    from orx.data.osm import run_query

    w, s, e, n = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform_bounds(*bounds)
    b = f"{s:.6f},{w:.6f},{n:.6f},{e:.6f}"
    q = f'[out:json][timeout:300];way["highway"]({b});(._;>;);out body;'
    cache.mkdir(parents=True, exist_ok=True)
    return run_query(q, url, cache)["elements"]


def write_osm_xml(elements: list[dict], path: Path) -> None:
    """OSM XML of Overpass elements for `netconvert --osm-files`."""
    import xml.etree.ElementTree as ET

    root = ET.Element("osm", version="0.6", generator="orx")
    for el in sorted(elements, key=lambda e: (e["type"] != "node", e["id"])):
        if el["type"] == "node":
            x = ET.SubElement(
                root, "node", id=str(el["id"]), lat=repr(el["lat"]), lon=repr(el["lon"])
            )
        elif el["type"] == "way":
            x = ET.SubElement(root, "way", id=str(el["id"]))
            for nd in el["nodes"]:
                ET.SubElement(x, "nd", ref=str(nd))
        else:
            continue
        for k, v in (el.get("tags") or {}).items():
            ET.SubElement(x, "tag", k=k, v=v)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    ET.ElementTree(root).write(tmp, encoding="utf-8", xml_declaration=True)
    tmp.replace(path)


@dataclass
class OsmGraph:
    """The drivable ways of an extract as lines in a projected CRS, with their junctions."""

    ways: pd.DataFrame  # way, highway, oneway, reverse, nodes, geometry
    junctions: set
    xy: dict  # node id: (x, y)

    @property
    def junction_xy(self) -> np.ndarray:
        return np.array([self.xy[n] for n in sorted(self.junctions)], dtype=float).reshape(-1, 2)


def osm_graph(elements: list[dict], crs: str) -> OsmGraph:
    tf = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    nodes = [e for e in elements if e["type"] == "node"]
    x, y = tf.transform([e["lon"] for e in nodes], [e["lat"] for e in nodes])
    xy = {e["id"]: (float(a), float(b)) for e, a, b in zip(nodes, x, y, strict=True)}
    rows, degree = [], {}
    for w in (e for e in elements if e["type"] == "way"):
        tags = w.get("tags") or {}
        raw = w["nodes"]
        nd = [n for k, n in enumerate(raw) if n in xy and (k == 0 or n != raw[k - 1])]
        if not is_drivable(tags) or len(nd) < 2:
            continue
        for k, n in enumerate(nd):
            degree[n] = degree.get(n, 0) + (2 if 0 < k < len(nd) - 1 else 1)
        rows.append(
            {
                "way": int(w["id"]),
                "highway": tags["highway"],
                "oneway": is_oneway(tags),
                "reverse": tags.get("oneway") == "-1",
                "nodes": nd,
                "geometry": shapely.LineString([xy[n] for n in nd]),
            }
        )
    cols = ["way", "highway", "oneway", "reverse", "nodes", "geometry"]
    return OsmGraph(pd.DataFrame(rows, columns=cols), {n for n, d in degree.items() if d >= 3}, xy)


def crossing_nodes(elements: list[dict], crs: str, gold_cfg: DictConfig) -> np.ndarray:
    """Marked crossing nodes by the tag rule of the tile selection, as (x, y) in `crs`."""
    from orx.data.gold import node_rule

    pts = [
        (e["lon"], e["lat"])
        for e in elements
        if e["type"] == "node" and node_rule(e.get("tags") or {}, gold_cfg) == "crossing"
    ]
    if not pts:
        return np.zeros((0, 2))
    lon, lat = zip(*pts, strict=True)
    tf = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    return np.column_stack(tf.transform(lon, lat))


def stations(g: OsmGraph, boxes: pd.Series, p: dict = PARAMS) -> pd.DataFrame:
    """Stations every `spacing_m` from the first node of each way, inside a box of `boxes`
    (tile: polygon) and at least `junction_m` from every junction, with the unit direction of
    the way (`dx`, `dy`)."""
    cols = ["station", "tile", "way", "highway", "s", "x", "y", "dx", "dy"]
    if g.ways.empty:
        return pd.DataFrame(columns=cols)
    tiles = shapely.STRtree(boxes.to_numpy())
    jxy = g.junction_xy
    jtree = cKDTree(jxy) if len(jxy) else None
    out = []
    for w in g.ways.itertuples():
        line = w.geometry
        s = np.arange(0.0, line.length, p["spacing_m"])
        pts = shapely.line_interpolate_point(line, s)
        # negative distances count from the end of a line, so clip to the line
        ahead = shapely.line_interpolate_point(line, np.minimum(s + 0.5, line.length))
        behind = shapely.line_interpolate_point(line, np.maximum(s - 0.5, 0.0))
        d = shapely.get_coordinates(ahead) - shapely.get_coordinates(behind)
        d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
        pi, ti = tiles.query(pts, predicate="within")
        if len(pi) == 0:
            continue
        xy = shapely.get_coordinates(pts)
        keep = np.ones(len(pi), bool)
        if jtree is not None:
            dist, _ = jtree.query(xy[pi])
            keep = dist >= p["junction_m"]
        for i, t in zip(pi[keep], ti[keep], strict=True):
            out.append((f"{w.way}_{i}", boxes.index[t], w.way, w.highway, s[i], *xy[i], *d[i]))
    return pd.DataFrame(out, columns=cols).sort_values("station", kind="stable")


# ---------------------------------------------------------------- lane model


@dataclass
class Layers:
    """A boolean surface raster and line polylines in map coordinates. The raster's upper left
    corner lies at (x0, y1), with square pixels of `gsd` metres."""

    surface: np.ndarray
    x0: float
    y1: float
    gsd: float
    lines: list[np.ndarray] = field(default_factory=list)

    def __post_init__(self):
        self._segs = None

    def segments(self, step: float):
        """Midpoints, unit directions, and lengths of the polylines cut into pieces of at most
        `step` metres, with a KD tree of the midpoints (None without lines)."""
        if self._segs is None:
            mids, dirs, lens = [np.zeros((0, 2))], [np.zeros((0, 2))], [np.zeros(0)]
            for xy in self.lines:
                if len(xy) < 2:
                    continue
                c = shapely.get_coordinates(shapely.segmentize(shapely.LineString(xy), step))
                v = np.diff(c, axis=0)
                n = np.linalg.norm(v, axis=1)
                ok = n > 0
                mids.append((c[:-1] + c[1:])[ok] / 2)
                dirs.append(v[ok] / n[ok, None])
                lens.append(n[ok])
            mids, dirs, lens = np.concatenate(mids), np.concatenate(dirs), np.concatenate(lens)
            self._segs = (mids, dirs, lens, cKDTree(mids) if len(mids) else None)
        return self._segs


def skeleton_lines(mask: np.ndarray, x0: float, y1: float, gsd: float) -> list[np.ndarray]:
    """The paths of the skeleton of `mask` (skan) as polylines in map coordinates. Isolated
    skeleton pixels have no length and are dropped; skan builds no path graph from them."""
    from scipy import ndimage
    from skan import Skeleton
    from skimage.morphology import skeletonize

    sk = skeletonize(np.asarray(mask, bool))
    k = np.ones((3, 3), np.uint8)
    sk &= ndimage.convolve(sk.astype(np.uint8), k, mode="constant") > 1
    if not sk.any():
        return []
    s = Skeleton(sk)
    out = []
    for i in range(s.n_paths):
        rc = s.path_coordinates(i)
        if len(rc) >= 2:
            out.append(np.column_stack([x0 + (rc[:, 1] + 0.5) * gsd, y1 - (rc[:, 0] + 0.5) * gsd]))
    return out


def pixel_to_map(geom, x0: float, y1: float, gsd: float):
    """A geometry in pixel coordinates (x = column, y = row) in map coordinates."""
    return shapely.transform(
        geom, lambda c: np.column_stack([x0 + c[:, 0] * gsd, y1 - c[:, 1] * gsd])
    )


def _runs(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Start and end (exclusive) indices of the runs of True."""
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


NONE = {"n": 0, "w": np.nan, "c": 0.0, "found": False, "inside": False}


def measure(layers: Layers, x: float, y: float, dx: float, dy: float, p: dict = PARAMS) -> dict:
    """The lane model at one station: lane count `n`, mean lane width `w`, carriageway width `c`,
    whether a carriageway was found (`found`), and whether it ends at least `margin_m` before both
    ends of the cross-section inside the raster (`inside`)."""
    step, half = p["step_m"], p["half_length_m"]
    u = np.arange(round(2 * half / step) + 1) * step - half
    nx, ny = -dy, dx
    col = np.floor((x + u * nx - layers.x0) / layers.gsd).astype(int)
    row = np.floor((layers.y1 - (y + u * ny)) / layers.gsd).astype(int)
    h, w = layers.surface.shape
    valid = (col >= 0) & (col < w) & (row >= 0) & (row < h)
    surf = np.zeros(len(u), bool)
    surf[valid] = layers.surface[row[valid], col[valid]]
    starts, ends = _runs(surf)
    if len(starts) == 0:
        return dict(NONE)
    gap = (starts[1:] - ends[:-1]) * step < p["close_m"]
    starts = starts[np.concatenate([[True], ~gap])]
    ends = np.concatenate([ends[:-1][~gap], ends[-1:]])
    a_u, b_u = u[starts] - step / 2, u[ends - 1] + step / 2
    dist = np.where((a_u <= 0) & (b_u >= 0), 0.0, np.minimum(np.abs(a_u), np.abs(b_u)))
    k = int(np.argmin(dist))
    if dist[k] > p["search_m"]:
        return dict(NONE)
    a, b = a_u[k], b_u[k]
    first, last = np.flatnonzero(valid)[[0, -1]]
    margin = p["margin_m"] / step
    inside = bool(starts[k] - first >= margin and last - (ends[k] - 1) >= margin)
    bounds = np.zeros(0)
    mids, dirs, lens, tree = layers.segments(p["densify_m"])
    if tree is not None:
        idx = np.asarray(tree.query_ball_point((x, y), np.hypot(p["strip_m"], half) + step), int)
        if len(idx):
            rel = mids[idx] - (x, y)
            t, lat = rel @ (dx, dy), rel @ (nx, ny)
            along = np.abs(dirs[idx] @ (dx, dy)) >= np.cos(np.radians(p["angle_deg"]))
            sel = along & (np.abs(t) <= p["strip_m"]) & (np.abs(lat) <= half)
            if sel.any():
                bins = np.rint((lat[sel] + half) / step).astype(int)
                hist = np.bincount(bins, weights=lens[idx][sel], minlength=len(u))[: len(u)]
                win = round(p["window_m"] / step)
                prof = np.convolve(hist, np.ones(2 * win + 1), mode="same")
                dmin = max(1, round(p["merge_m"] / step))
                peaks, _ = find_peaks(prof, height=p["min_line_m"], distance=dmin)
                bounds = u[peaks]
                bounds = bounds[(bounds > a) & (bounds < b)]
    gaps = np.diff(np.concatenate([[a], np.sort(bounds), [b]]))
    lanes = gaps[gaps >= p["min_lane_m"]]
    return {
        "n": len(lanes),
        "w": float(lanes.mean()) if len(lanes) else np.nan,
        "c": float(b - a),
        "found": True,
        "inside": inside,
    }


def measure_tile(layers: Layers, st: pd.DataFrame, p: dict = PARAMS) -> pd.DataFrame:
    """The lane model at the stations `st` of one tile."""
    rows = [
        {"station": r.station, **measure(layers, r.x, r.y, r.dx, r.dy, p)} for r in st.itertuples()
    ]
    return pd.DataFrame(rows, columns=MEASURE_COLS)


# ---------------------------------------------------------------- SUMO


def way_id(edge_id: str) -> int | None:
    """The OSM way id of a netconvert edge id such as `-123#4`."""
    head = edge_id.lstrip("-").split("#")[0]
    return int(head) if head.isdigit() else None


def motor_lanes(edge) -> list:
    """The lanes of a SUMO edge that admit passenger cars or buses."""
    return [ln for ln in edge.getLanes() if ln.allows("passenger") or ln.allows("bus")]


def is_junction(node) -> bool:
    """A SUMO node with at least three neighbours over edges with motor lanes, as the junctions
    of the stations count only drivable ways."""
    nbrs = {e.getFromNode().getID() for e in node.getIncoming() if motor_lanes(e)}
    nbrs |= {e.getToNode().getID() for e in node.getOutgoing() if motor_lanes(e)}
    return len(nbrs - {node.getID()}) >= 3


def sumo_edges(net_path: Path, crs: str) -> dict[int, list[dict]]:
    """The edges of a SUMO network built from OSM, by way id: the widths of the lanes that admit
    passenger cars or buses, the shape in `crs`, the direction, and the midpoint of the lane ends
    when the edge ends at a junction (`is_junction`)."""
    import sumolib

    net = sumolib.net.readNet(str(net_path))
    off = net.getLocationOffset()
    tf = Transformer.from_crs(net.getGeoProj().crs, crs, always_xy=True)

    def to_crs(points) -> np.ndarray:
        a = np.asarray(points, float)[:, :2]
        return np.column_stack(tf.transform(a[:, 0] - off[0], a[:, 1] - off[1]))

    out: dict[int, list[dict]] = {}
    for e in net.getEdges():
        wid = way_id(e.getID())
        lanes = motor_lanes(e)
        if wid is None or not lanes:
            continue
        junction = is_junction(e.getToNode())
        stop = to_crs([ln.getShape()[-1] for ln in lanes]).mean(axis=0) if junction else None
        out.setdefault(wid, []).append(
            {
                "id": e.getID(),
                "reverse": e.getID().startswith("-"),
                "line": shapely.LineString(to_crs(e.getShape())),
                "widths": [ln.getWidth() for ln in lanes],
                "stop": stop,
            }
        )
    return out


def measure_osm(edges: dict[int, list[dict]], st: pd.DataFrame) -> pd.DataFrame:
    """The OSM pipeline at the stations `st`: the lanes of the nearest edge of the way per
    direction."""
    rows = []
    for r in st.itertuples():
        pt, widths = shapely.Point(r.x, r.y), []
        for reverse in (False, True):
            cands = [e for e in edges.get(int(r.way), []) if e["reverse"] == reverse]
            if cands:
                widths += min(cands, key=lambda e: e["line"].distance(pt))["widths"]
        n = len(widths)
        rows.append(
            {
                "station": r.station,
                "n": n,
                "w": float(np.mean(widths)) if n else np.nan,
                "c": float(np.sum(widths)),
                "found": n > 0,
                "inside": True,
            }
        )
    return pd.DataFrame(rows, columns=MEASURE_COLS)


def stop_points(edges: dict[int, list[dict]]) -> np.ndarray:
    pts = [e["stop"] for v in edges.values() for e in v if e["stop"] is not None]
    return np.asarray(pts, float).reshape(-1, 2)


# ---------------------------------------------------------------- instances


def instance_centroids(mask: np.ndarray, radius: int, x0: float, y1: float, gsd: float):
    """Centroids in map coordinates of the instances of a layer, as in the instance F1."""
    from scipy import ndimage

    from orx.layer_metrics import _components

    lab, keep = _components(np.asarray(mask, bool), radius)
    ids = np.flatnonzero(keep)
    if not len(ids):
        return np.zeros((0, 2))
    rc = np.asarray(ndimage.center_of_mass(np.ones(lab.shape), lab, ids), float).reshape(-1, 2)
    return np.column_stack([x0 + (rc[:, 1] + 0.5) * gsd, y1 - (rc[:, 0] + 0.5) * gsd])


def raster_instances(stack: np.ndarray, tile: str, x0: float, y1: float, gsd: float) -> list:
    """Crossing (L2) and stop (L3) centroids of a layer stack (values 1 are positive)."""
    from orx.layer_metrics import INSTANCE_LAYERS

    rows = []
    for kind, k in (("crossing", 2), ("stop", 3)):
        for cx, cy in instance_centroids(stack[k] == 1, INSTANCE_LAYERS[k], x0, y1, gsd):
            rows.append((tile, kind, float(cx), float(cy)))
    return rows


def match(ref: np.ndarray, pred: np.ndarray, max_m: float = 5.0) -> np.ndarray:
    """Distances of the greedy one-to-one matches within `max_m` between two point sets."""
    ref, pred = np.asarray(ref, float).reshape(-1, 2), np.asarray(pred, float).reshape(-1, 2)
    if not len(ref) or not len(pred):
        return np.zeros(0)
    d = np.linalg.norm(ref[:, None] - pred[None], axis=2)
    pairs = sorted(zip(*np.nonzero(d <= max_m), strict=True), key=lambda ij: d[ij])
    used_r, used_p, out = set(), set(), []
    for i, j in pairs:
        if i not in used_r and j not in used_p:
            used_r.add(i)
            used_p.add(j)
            out.append(d[i, j])
    return np.asarray(out)


# ---------------------------------------------------------------- stage `lanes`


def lanes_dir(country: str) -> Path:
    return data_dir() / "lanes" / country


def file_hash(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def is_current(path: Path, settings: dict, force: bool = False) -> bool:
    meta = path.with_suffix(".json")
    return (
        not force
        and path.is_file()
        and meta.is_file()
        and json.loads(meta.read_text()) == json.loads(json.dumps(settings))
    )


def instances_path(path: Path) -> Path:
    return path.with_name(path.stem + "_instances.csv")


def write_outputs(path: Path, df: pd.DataFrame, inst: list, settings: dict) -> None:
    """A measurement, its instance centroids, and then its settings file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, lineterminator="\n")
    pd.DataFrame(inst, columns=INSTANCE_COLS).to_csv(
        instances_path(path), index=False, lineterminator="\n"
    )
    path.with_suffix(".json").write_text(json.dumps(settings, indent=2))


def tile_table(gold_cfg: DictConfig, country: str) -> pd.DataFrame:
    """The T1 tiles of a country with their boxes (index: tile)."""
    from orx.data.gold import root

    t = pd.read_csv(root(gold_cfg) / "tiles.csv")
    t = t[t.country == country].set_index("tile").sort_index()
    size = float(gold_cfg.tile_px) * float(gold_cfg.gsd_m)
    t["box"] = shapely.box(t.x0, t.y1 - size, t.x0 + size, t.y1)
    return t


def prepare(m: DictConfig, country: str, force: bool = False) -> dict:
    """The label-free part of a country: extract, OSM XML, netconvert network, stations, and the
    OSM pipeline."""
    from orx.data.gold import load_cfg
    from orx.export import netconvert

    gcfg, p = load_cfg(), params(m)
    tiles = tile_table(gcfg, country)
    crs = str(tiles.crs.iloc[0])
    d = lanes_dir(country)
    bounds = square_bounds(list(tiles.box), float(m.lanes.margin_m))
    elements = overpass_elements(bounds, crs, gcfg.overpass_url, d / "overpass")
    osm, net = d / "extract.osm", d / "osm.net.xml"
    if force or not osm.is_file():
        write_osm_xml(elements, osm)
    if force or not net.is_file():
        netconvert("--osm-files", osm, "-o", net)
    st_path = d / "stations.csv"
    if force or not st_path.is_file():
        st = stations(osm_graph(elements, crs), tiles.box, p)
        st.to_csv(st_path, index=False, lineterminator="\n")
        log.info("%s: %d stations in %d tiles", country, len(st), st.tile.nunique())
    st = pd.read_csv(st_path)
    out = d / "osm.csv"
    s = {"version": VERSION, "params": p, "stations": file_hash(st_path), "net": file_hash(net)}
    if not is_current(out, s, force):
        edges = sumo_edges(net, crs)
        inst = []
        for kind, pts in (
            ("crossing", crossing_nodes(elements, crs, gcfg)),
            ("stop", stop_points(edges)),
        ):
            for tile, r in tiles.iterrows():
                if len(pts):
                    inside = shapely.contains_xy(r.box, pts[:, 0], pts[:, 1])
                    inst += [(tile, kind, float(x), float(y)) for x, y in pts[inside]]
        write_outputs(out, measure_osm(edges, st), inst, s)
    return {"tiles": tiles, "stations": st_path, "crs": crs}


def label_paths(gcfg: DictConfig, annotator: str) -> tuple[Path, Path]:
    from orx.data.gold import root

    return root(gcfg) / f"manifest_{annotator}.csv", root(gcfg) / f"vectors_{annotator}.csv"


def measure_labels(m: DictConfig, country: str, prep: dict, force: bool = False) -> bool:
    """The reference and the gold layer pipeline of a country. False without labels."""
    import rasterio

    from orx.data.gold import load_cfg, root

    gcfg, p = load_cfg(), params(m)
    annotator = str(m.lanes.annotator)
    manifest, vectors = label_paths(gcfg, annotator)
    if not manifest.is_file() or not vectors.is_file():
        log.info("%s: no T1 labels of %s yet; reference skipped", country, annotator)
        return False
    man = pd.read_csv(manifest)
    man = man[man.split == country].sort_values("id")
    h = hashlib.sha256(file_hash(vectors).encode())
    for f in man["mask"]:
        h.update(file_hash(root(gcfg) / f).encode())
    st = pd.read_csv(prep["stations"])
    s = {"version": VERSION, "params": p, "stations": file_hash(prep["stations"])}
    s["labels"] = h.hexdigest()[:16]
    d = lanes_dir(country)
    ref_path, gold_path = d / f"reference_{annotator}.csv", d / f"gold_{annotator}.csv"
    if is_current(ref_path, s, force) and is_current(gold_path, s, force):
        return True
    vec = pd.read_csv(vectors)
    gsd = float(gcfg.gsd_m)
    ref, gold, ref_inst, gold_inst = [], [], [], []
    for r in man.itertuples():
        t = prep["tiles"].loc[r.id]
        x0, y1 = float(t.x0), float(t.y1)
        with rasterio.open(root(gcfg) / r.mask) as src:
            stack = src.read()
        lines = []
        for v in vec[vec.tile == r.id].itertuples():
            g = pixel_to_map(shapely.from_wkt(v.wkt), x0, y1, gsd)
            if v.label in LINE_LABELS and v.kind == "path":
                lines.append(shapely.get_coordinates(g))
            elif (v.label == "crossing" and v.kind == "area") or (
                v.label in STOP_LABELS and v.kind == "path"
            ):
                kind = "crossing" if v.label == "crossing" else "stop"
                ref_inst.append((r.id, kind, g.centroid.x, g.centroid.y))
        tile_st = st[st.tile == r.id]
        surface = stack[0] == 1
        ref.append(measure_tile(Layers(surface, x0, y1, gsd, lines), tile_st, p))
        g_lines = skeleton_lines(stack[1] == 1, x0, y1, gsd)
        gold.append(measure_tile(Layers(surface, x0, y1, gsd, g_lines), tile_st, p))
        gold_inst += raster_instances(stack, r.id, x0, y1, gsd)
    write_outputs(ref_path, pd.concat(ref, ignore_index=True), ref_inst, s)
    write_outputs(gold_path, pd.concat(gold, ignore_index=True), gold_inst, s)
    return True


def measure_runs(m: DictConfig, country: str, prep: dict, device=None, force=False) -> None:
    """The layer pipeline of a country for every run of the matrix."""
    from orx.ablate import runs
    from orx.config import load_config
    from orx.data.gold import load_cfg
    from orx.data.layer_dataset import label_fingerprint
    from orx.evaluate import target_config
    from orx.markings import eval_settings, predict_target
    from orx.train import run_dir

    gcfg, p = load_cfg(), params(m)
    target, ckpt = str(m.lanes.targets[country]), str(m.lanes.ckpt)
    st = pd.read_csv(prep["stations"])
    gsd = float(gcfg.gsd_m)
    for exp, seed in runs(m):
        cfg = load_config(exp)
        data_cfg, split = target_config(cfg, target)
        s = {
            "version": VERSION,
            "params": p,
            "stations": file_hash(prep["stations"]),
            "labels": label_fingerprint(data_cfg, split),
            "eval": eval_settings(cfg),
        }
        out = run_dir(cfg, seed) / f"lanes_{target}_{ckpt}.csv"
        if is_current(out, s, force):
            continue
        preds = predict_target(cfg, seed, target, ckpt=ckpt, device=device)
        rows, inst = [], []
        for tile, stack in sorted(preds.items()):
            t = prep["tiles"].loc[tile]
            x0, y1 = float(t.x0), float(t.y1)
            stack = stack.astype(np.uint8)
            lines = skeleton_lines(stack[1] == 1, x0, y1, gsd)
            layers = Layers(stack[0] == 1, x0, y1, gsd, lines)
            rows.append(measure_tile(layers, st[st.tile == tile], p))
            inst += raster_instances(stack, tile, x0, y1, gsd)
        write_outputs(out, pd.concat(rows, ignore_index=True), inst, s)
        log.info("%s seed %d: lanes on %s", exp, seed, target)


def run_matrix(m: DictConfig, force: bool = False, device: str | None = None) -> list[str]:
    """The `lanes` stage of `orx ablate`."""
    failed = []
    for country in m.lanes.targets:
        try:
            prep = prepare(m, country, force)
            if measure_labels(m, country, prep, force):
                measure_runs(m, country, prep, device, force)
        except Exception:
            log.exception("lanes failed: %s", country)
            failed.append(f"lanes {country}")
    return failed


# ---------------------------------------------------------------- analysis


def _read(path: Path) -> pd.DataFrame | None:
    return pd.read_csv(path) if path.is_file() else None


def run_files(m: DictConfig, country: str, suffix: str = "") -> list[Path]:
    """The layer measurements of every run of the matrix that exist."""
    from orx.ablate import runs
    from orx.config import load_config
    from orx.train import run_dir

    target, ckpt = str(m.lanes.targets[country]), str(m.lanes.ckpt)
    files = [run_dir(load_config(e), s) / f"lanes_{target}_{ckpt}{suffix}.csv" for e, s in runs(m)]
    return [f for f in files if f.is_file()]


def station_metrics(ref: pd.DataFrame, src: pd.DataFrame) -> pd.DataFrame:
    """Errors of one measurement against the reference, per station."""
    j = ref.merge(src, on="station", suffixes=("_ref", ""))
    return pd.DataFrame(
        {
            "station": j.station,
            "count_err": (j.n - j.n_ref).abs().astype(float),
            "count_acc": (j.n == j.n_ref).astype(float),
            "width_err": (j.w - j.w_ref).abs(),
            "carriageway_err": (j.c - j.c_ref).abs(),
        }
    )


def collect_country(m: DictConfig, country: str) -> pd.DataFrame | None:
    """Per station: tile, the reference measurement, the station sets (`h3d`, `one_lane`), and
    the metrics of every source (`<source>_<metric>`), with the layer pipeline averaged over its
    runs. None without the reference."""
    d, annotator = lanes_dir(country), str(m.lanes.annotator)
    ref = _read(d / f"reference_{annotator}.csv")
    st = _read(d / "stations.csv")
    if ref is None or st is None:
        return None
    out = st[["station", "tile"]].merge(ref, on="station")
    out["h3d"] = out.inside & (out.n >= 2)
    out["one_lane"] = out.inside & (out.n == 1)
    for name, src in (("osm", _read(d / "osm.csv")), ("gold", _read(d / f"gold_{annotator}.csv"))):
        if src is not None:
            met = station_metrics(ref, src).set_index("station").add_prefix(f"{name}_")
            out = out.merge(met, left_on="station", right_index=True, how="left")
    per_run = [station_metrics(ref, pd.read_csv(f)) for f in run_files(m, country)]
    if per_run:
        mean = pd.concat(per_run).groupby("station").mean().add_prefix("layers_")
        out = out.merge(mean, left_on="station", right_index=True, how="left")
    out["country"] = country
    out["layer_runs"] = len(per_run)
    return out


def tile_means(st: pd.DataFrame, mask: pd.Series) -> pd.DataFrame:
    cols = [f"{s}_{k}" for s in SOURCES for k in METRICS if f"{s}_{k}" in st]
    return st[mask].groupby("tile")[cols].mean()


TESTS = (  # metric, a, b: a positive difference a minus b favours the layer pipeline
    ("count_err", "osm", "layers"),
    ("width_err", "osm", "layers"),
    ("carriageway_err", "osm", "layers"),
    ("count_acc", "layers", "osm"),
)


def tests(m: DictConfig, tiles: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """H3d on the confirmatory country (Holm over its count and width errors) and every other
    comparison as an exploratory test with an unadjusted p-value."""
    from orx.stats import block_ci, holm, paired_test

    r, conf = m.report, str(m.report.confirmatory)
    rows = []
    for country, t in tiles.items():
        for metric, a, b in TESTS:
            ca, cb = f"{a}_{metric}", f"{b}_{metric}"
            if ca not in t or cb not in t:
                continue
            test = country == conf and metric in ("count_err", "width_err")
            res = paired_test(t[ca].to_numpy(), t[cb].to_numpy())
            diff = (t[ca] - t[cb]).dropna()
            lo, hi = block_ci(
                diff.to_numpy(), diff.index.to_numpy(), int(r.n_resamples), seed=int(r.seed)
            )
            if res["n_pairs"] < int(r.min_tiles):
                res["p"] = float("nan")
            rows.append(
                {"kind": "test" if test else "exploratory", "hypothesis": "H3d" if test else "",
                 "country": country, "metric": metric, "a": a, "b": b, **res,
                 "ci_low": lo, "ci_high": hi}
            )  # fmt: skip
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    fam = df.kind == "test"
    df["p_holm"] = np.nan
    df.loc[fam, "p_holm"] = holm(df.loc[fam, "p"].to_numpy(), float(r.alpha))
    sig = fam & (df.p_holm < float(r.alpha))
    df["holds"] = sig & (df.r_rb > 0)
    df["against"] = sig & (df.r_rb < 0)
    return df


def decide(t: pd.DataFrame) -> pd.DataFrame:
    """H3d: supported when both tests hold, partially supported when one does."""
    fam = t[t.kind == "test"] if not t.empty else t
    tested = int(fam.p_holm.notna().sum()) if len(fam) else 0
    holding = int(fam.holds.sum()) if len(fam) else 0
    if tested < 2:
        status = "untested"
    elif fam.against.any():
        status = "contradicted"
    else:
        status = {2: "supported", 1: "partially supported"}.get(holding, "not supported")
    row = {"hypothesis": "H3d", "tests": tested, "holding": holding, "status": status}
    return pd.DataFrame([row])


def describe(m: DictConfig, st: pd.DataFrame) -> pd.DataFrame:
    """Mean tile metric of every source and station set, with tile bootstrap CIs."""
    from orx.stats import block_ci

    r, rows = m.report, []
    for subset in ("h3d", "one_lane"):
        t = tile_means(st, st[subset])
        for src in SOURCES:
            row = {"country": st.country.iloc[0], "stations": subset, "source": src,
                   "n_tiles": len(t), "n_stations": int(st[subset].sum())}  # fmt: skip
            for metric in METRICS:
                c = f"{src}_{metric}"
                v = t[c].dropna() if c in t else pd.Series(dtype=float)
                lo, hi = block_ci(
                    v.to_numpy(), v.index.to_numpy(), int(r.n_resamples), seed=int(r.seed)
                )
                row[metric] = v.mean() if len(v) else np.nan
                row[f"{metric}_lo"], row[f"{metric}_hi"] = lo, hi
            rows.append(row)
    return pd.DataFrame(rows)


def instance_table(m: DictConfig, country: str) -> pd.DataFrame:
    """Matched crossings and stop instances of every source against the reference, per tile
    and run."""
    from orx.data.gold import load_cfg

    d, annotator = lanes_dir(country), str(m.lanes.annotator)
    ref = _read(instances_path(d / f"reference_{annotator}.csv"))
    manifest, _ = label_paths(load_cfg(), annotator)
    if ref is None or not manifest.is_file():
        return pd.DataFrame()
    man = pd.read_csv(manifest)
    tiles = sorted(man[man.split == country].id.astype(str))
    srcs = {
        "osm": [_read(instances_path(d / "osm.csv"))],
        "gold": [_read(instances_path(d / f"gold_{annotator}.csv"))],
        "layers": [pd.read_csv(f) for f in run_files(m, country, "_instances")],
    }
    rows = []
    for src, frames in srcs.items():
        for k, f in enumerate(frames):
            if f is None:
                continue
            for kind in ("crossing", "stop"):
                for tile in tiles:
                    a = ref[(ref.tile == tile) & (ref.kind == kind)][["x", "y"]].to_numpy()
                    b = f[(f.tile == tile) & (f.kind == kind)][["x", "y"]].to_numpy()
                    dist = match(a, b, float(m.lanes.match_m))
                    rows.append(
                        {"country": country, "source": src, "run": k, "kind": kind, "tile": tile,
                         "n_ref": len(a), "n_pred": len(b), "n_match": len(dist),
                         "dist_sum": float(dist.sum())}
                    )  # fmt: skip
    return pd.DataFrame(rows)


def instance_summary(m: DictConfig, inst: pd.DataFrame) -> pd.DataFrame:
    """Recall, precision, and mean matched distance per source, pooled over tiles and runs, with
    a tile bootstrap CI of the recall."""
    from orx.stats import block_ratio_ci

    if inst.empty:
        return pd.DataFrame()
    rows = []
    for (country, src, kind), g in inst.groupby(["country", "source", "kind"]):
        t = g.groupby("tile")[["n_ref", "n_pred", "n_match", "dist_sum"]].sum()
        lo, hi = block_ratio_ci(
            t, "n_match", "n_ref", n_resamples=int(m.report.n_resamples), seed=int(m.report.seed)
        )
        runs = g.run.nunique()
        rows.append(
            {"country": country, "source": src, "kind": kind, "n_tiles": len(t),
             "n_ref": t.n_ref.sum() / runs, "n_pred": t.n_pred.sum() / runs,
             "recall": t.n_match.sum() / t.n_ref.sum() if t.n_ref.sum() else np.nan,
             "recall_lo": lo, "recall_hi": hi,
             "precision": t.n_match.sum() / t.n_pred.sum() if t.n_pred.sum() else np.nan,
             "dist_m": t.dist_sum.sum() / t.n_match.sum() if t.n_match.sum() else np.nan}
        )  # fmt: skip
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- report

SOURCE_NAMES = {"osm": "OSM, netconvert", "layers": "R layered", "gold": "Gold layers"}
METRIC_NAMES = {
    "count_err": "Lane count error",
    "count_acc": "Lane count accuracy",
    "width_err": "Lane width error (m)",
    "carriageway_err": "Carriageway width error (m)",
}
COUNTRIES = {"nl": "Dutch", "ch": "Swiss"}
SUBSETS = {"h3d": "two or more lanes", "one_lane": "one lane"}


def _ci(v: float, lo: float, hi: float, digits: int = 3) -> str:
    from orx.report import _num

    if pd.isna(v):
        return ""
    return _num(v, digits) + ("" if pd.isna(lo) else f" [{_num(lo, digits)}, {_num(hi, digits)}]")


def tables(t, desc, inst, check, carla=None) -> dict[str, str]:
    """The marked E-B6 tables of `docs/report.md`."""
    from orx.data.card import md
    from orx.report import _num, _p

    out = {}
    if len(t):
        rows = [
            {"Tiles of": COUNTRIES.get(r.country, r.country), "Hypothesis": r.hypothesis,
             "Metric": METRIC_NAMES[r.metric],
             "Comparison": f"{SOURCE_NAMES[r.a]} minus {SOURCE_NAMES[r.b]}",
             "Tiles": r.n_pairs, "Mean difference [95% CI]": _ci(r.mean_diff, r.ci_low, r.ci_high),
             "r": _num(r.r_rb, 2), "p": _p(r.p), "Holm p": _p(r.p_holm)}
            for r in t.itertuples()
        ]  # fmt: skip
        out["e_b6: lane tests"] = md(pd.DataFrame(rows))
    if len(desc):
        rows = []
        for r in desc.itertuples():
            row = {"Tiles of": COUNTRIES.get(r.country, r.country), "Stations": SUBSETS[r.stations],
                   "Source": SOURCE_NAMES[r.source], "Tiles": r.n_tiles}  # fmt: skip
            for k in METRICS:
                lo, hi = getattr(r, f"{k}_lo"), getattr(r, f"{k}_hi")
                row[METRIC_NAMES[k]] = _ci(getattr(r, k), lo, hi, 2)
            rows.append(row)
        out["e_b6: lane metrics"] = md(pd.DataFrame(rows))
    if len(inst):
        rows = [
            {"Tiles of": COUNTRIES.get(r.country, r.country), "Instances": r.kind,
             "Source": SOURCE_NAMES[r.source], "Tiles": r.n_tiles,
             "Reference": _num(r.n_ref, 0), "Predicted": _num(r.n_pred, 1),
             "Recall [95% CI]": _ci(r.recall, r.recall_lo, r.recall_hi),
             "Precision": _num(r.precision), "Mean distance (m)": _num(r.dist_m, 2)}
            for r in inst.itertuples()
        ]  # fmt: skip
        out["e_b6: instances"] = md(pd.DataFrame(rows))
    if check:
        row = {"Block group": check["group"], "Blocks": check["blocks"],
               "Segments": check["segments"], "Measured segments": check["measured_segments"],
               "Stations with lanes": f"{check['stations_with_lanes']} of {check['stations']}",
               "Edges": check["edges"], "Lanes": check["lanes"],
               "Reimported edges": check["reimported_edges"],
               "Reimported lanes": check["reimported_lanes"],
               "Edges with their lane count": f"{check['kept_lane_count']} of {check['edges']}",
               "Check": "passed" if check["passed"] else "failed"}  # fmt: skip
        out["e_b6: export"] = md(pd.DataFrame([row]))
    if carla:
        rows = []
        for key, name in (("parse", "Client library, no server"), ("server", "Standalone mode")):
            r = carla[key]
            status = ("passed" if r["passed"] else "failed") if key == "parse" else r["status"]
            veh = r.get("vehicle") or {}
            width = _num(r["max_width_diff_m"], 3) if "max_width_diff_m" in r else ""
            height = _num(veh["height_m"], 2) if "height_m" in veh else ""
            rows.append(
                {"Check": name, "CARLA": carla["settings"]["carla"], "Roads": r.get("roads", ""),
                 "Roads with their lane count": r.get("kept_lane_count", ""),
                 "Largest width difference (m)": width, "Vehicle height above lane (m)": height,
                 "Status": status}
            )  # fmt: skip
        out["e_b6: carla"] = md(pd.DataFrame(rows))
    return out


def report(m: DictConfig, doc: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pool the E-B6 measurements, test H3d, write `results/<name>/`, and fill
    `docs/report.md`."""
    from orx.data.card import fill
    from orx.export import export_dir
    from orx.paths import repo_root, results_dir
    from orx.report import compute_table

    out = results_dir() / m.name
    out.mkdir(parents=True, exist_ok=True)
    st, tiles, desc, inst = [], {}, [], []
    for country in m.lanes.targets:
        s = collect_country(m, country)
        if s is None:
            continue
        st.append(s)
        tiles[country] = tile_means(s, s.h3d)
        desc.append(describe(m, s))
        inst.append(instance_table(m, country))
    t = tests(m, tiles)
    desc = pd.concat(desc, ignore_index=True) if desc else pd.DataFrame()
    inst_sum = instance_summary(m, pd.concat(inst, ignore_index=True)) if inst else pd.DataFrame()
    check_path = export_dir() / "check.json"
    check = json.loads(check_path.read_text()) if check_path.is_file() else None
    carla_path = export_dir() / "carla_check.json"
    carla = json.loads(carla_path.read_text()) if carla_path.is_file() else None
    frames = {
        "stations": pd.concat(st, ignore_index=True) if st else pd.DataFrame(),
        "tiles": pd.concat(tiles, names=["country"]).reset_index() if tiles else pd.DataFrame(),
        "tests": t,
        "hypotheses": decide(t),
        "metrics": desc,
        "instances": inst_sum,
        "export": pd.DataFrame([check]) if check else pd.DataFrame(),
        "carla": pd.json_normalize(carla) if carla else pd.DataFrame(),
    }
    for name, df in frames.items():
        path = out / f"{name}.csv"
        if len(df):
            df.to_csv(path, index=False, lineterminator="\n")
        else:
            path.unlink(missing_ok=True)
    doc = doc or repo_root() / "docs" / "report.md"
    if doc.is_file():
        text = doc.read_text(encoding="utf-8")
        body = tables(t, desc, inst_sum, check, carla)
        compute = compute_table(results_dir() / "phase5" / "compute.csv")
        if compute:
            body["phase5: compute"] = compute
        doc.write_text(fill(text, body), encoding="utf-8", newline="\n")
    return desc, t
