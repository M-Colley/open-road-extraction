"""Seeded synthetic aerial road scenes with exact labels for five layers (Track B pretraining).

Layers (uint8, 0 or 1): surface (L0, amodal carriageway), line (L1, visible longitudinal paint),
crossing (L2, amodal zebra rectangle), stop (L3, visible stop lines and shark teeth), arrow (L4,
visible arrows). Visible paint is paint with final alpha >= 0.5 that is not covered by a vehicle or
a tree crown. Shadows do not hide paint.

All geometry is in metres in a scene frame (x right, y down) and is rasterized with
`cv2.fillPoly` at a supersampling factor (default 4) with 1/16 px vertex precision. Every random
choice comes from `np.random.default_rng(seed)`. The streams of the components (layout, markings,
texture, wear, occluders, sensor, background) are spawned from one `SeedSequence`, so a
leave-one-out switch changes only its own component.

Offsets across a road are measured along n = (-ty, tx) of the centreline tangent t. Lanes at
positive offsets travel along +t (right-hand traffic on screen), lanes at negative offsets travel
along -t.
"""

from __future__ import annotations

import concurrent.futures as cf
import functools
import json
import math
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from statistics import NormalDist

import cv2
import numpy as np
import pandas as pd
import rasterio
from omegaconf import DictConfig, OmegaConf
from shapely import affinity
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, box
from shapely.ops import substring, unary_union

from orx.paths import configs_dir

LAYERS = ("surface", "line", "crossing", "stop", "arrow")
CAT_LINE, CAT_SHARK, CAT_ARROW, CAT_ZEBRA, CAT_STOP = 1, 2, 3, 4, 5
_SHIFT = 4
_SCALE = 1 << _SHIFT

# Marking dimensions in metres. Sources:
# - CROW publication 207 "Richtlijnen voor de bebakening en markering van wegen" (2024), Table 3.1
#   (line widths) and section 3.4 (1-3 lines inside built-up areas).
# - CROW "Verkeerstekens" (2015 text) on the CROW Kennisbank: block marking 1.00 m block and 3.00 m
#   gap, 0.45 or 0.30 m wide; zebra stripes 0.50 m with 0.50 m gaps; stop line at least 0.20 m.
# - CROW 207 section 2.2.1: shark teeth base 0.50 m, height 0.50 m inside and 0.70 m outside
#   built-up areas, gap about equal to the base.
# - CROW Ontwerpwijzer fietsverkeer: cycle lane 1.70 to 2.25 m.
# - Rijkswaterstaat motorway design guideline: lane at least 3.50 m.
# - Arrow lengths 5.0 m and 7.5 m are the lengths in Rijkswaterstaat GDR arrow types.
# - The 3 m line and 9 m gap of motorway lane lines is the Wegenwiki "Deelstreep" value.
# - Arrow shapes (shaft, triangular head, bend of 45 to 90 degrees) are approximations drawn from
#   8 cm orthophotos, not from a standard.
SPEC = {
    "urban": {  # 50 km/h
        "lane_w": (2.75, 3.25),
        "line_w": 0.10,
        "sep_dash": (1.0, 3.0),
        "centre": {"none": 0.30, "solid": 0.25, "dashed": 0.30, "double": 0.15},
        "centre_dash": (1.0, 3.0),
        "edge": {"none": 0.5, "solid": 0.5},
        "double_gap": 0.10,
        "p_cycle": 0.35,
        "cycle_w": (1.70, 2.25),
        "cycle_div_w": 0.10,
        "cycle_div_dash": (1.0, 1.0),
        "arrow_len": 5.0,
        "shark": {"base": 0.50, "height": 0.50, "gap": 0.50},
        "zebra": {"stripe": 0.50, "gap": 0.50, "length": (3.0, 5.0)},
        "stop_w": (0.20, 0.30),
    },
    "rural": {  # 80 km/h
        "lane_w": (3.0, 3.5),
        "line_w": 0.15,
        "centre": {"dashed": 0.5, "solid": 0.25, "double": 0.25},
        "centre_dash": (3.0, 9.0),
        "edge": {"none": 0.4, "solid": 0.6},
        "double_gap": 0.15,
        "arrow_len": 7.5,
        "shark": {"base": 0.50, "height": 0.70, "gap": 0.50},
        "stop_w": (0.20, 0.30),
    },
    "motorway": {  # one carriageway
        "lane_w": (3.5, 3.75),
        "n_lanes": (2, 4),
        "line_w": 0.15,
        "lane_dash": (3.0, 9.0),
        "edge_w": 0.20,
        "p_extra_lane": 0.3,
        "block": {"width": 0.45, "dash": (1.0, 3.0)},
        "arrow_len": 7.5,
    },
}


# ------------------------------------------------------------------ configuration


@functools.cache
def _default_cfg() -> dict:
    return OmegaConf.to_container(OmegaConf.load(configs_dir() / "synth" / "default.yaml"))


def _deep_merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = (
            _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
        )
    return out


def as_dict(cfg) -> dict:
    """A plain dict with the defaults filled in."""
    if isinstance(cfg, DictConfig):
        cfg = OmegaConf.to_container(cfg, resolve=True)
    return _deep_merge(_default_cfg(), dict(cfg or {}))


def load_synth_cfg(name: str = "default", overrides: list[str] | None = None) -> DictConfig:
    cfg = OmegaConf.load(configs_dir() / "synth" / f"{name}.yaml")
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(list(overrides)))
    return cfg


# ------------------------------------------------------------------ raster helpers


def _polys(g):
    if g is None or g.is_empty:
        return
    if isinstance(g, Polygon):
        yield g
    elif isinstance(g, (MultiPolygon,)) or g.geom_type == "GeometryCollection":
        for sub in g.geoms:
            yield from _polys(sub)


class _Raster:
    """Metres to supersampled pixels. Pixel i covers [i, i + 1) in canvas units."""

    def __init__(self, px: int, gsd: float, ss: int):
        self.px, self.ss, self.n = px, ss, px * ss
        self.k = ss / gsd

    def ring(self, ring, origin=(0.0, 0.0)) -> np.ndarray:
        a = (np.asarray(ring.coords)[:, :2] * self.k - 0.5 - np.asarray(origin)) * _SCALE
        return np.clip(np.rint(a), -1e9, 1e9).astype(np.int32).reshape(-1, 1, 2)

    def fill(self, canvas, geoms, value, origin=(0.0, 0.0)) -> None:
        for g in geoms:
            for poly in _polys(g):
                rings = [self.ring(poly.exterior, origin)]
                rings += [self.ring(r, origin) for r in poly.interiors]
                cv2.fillPoly(canvas, [r for r in rings if len(r) >= 3], value, cv2.LINE_8, _SHIFT)

    def bbox(self, g, pad=2):
        x0, y0, x1, y1 = g.bounds
        return (
            max(math.floor(x0 * self.k) - pad, 0),
            max(math.floor(y0 * self.k) - pad, 0),
            min(math.ceil(x1 * self.k) + pad, self.n),
            min(math.ceil(y1 * self.k) + pad, self.n),
        )

    def shade(self, canvas, g, factor: float) -> None:
        """Darken a uint8 shade map (255 = 1.0) inside g to at most factor."""
        x0, y0, x1, y1 = self.bbox(g)
        if x1 <= x0 or y1 <= y0:
            return
        tmp = np.zeros((y1 - y0, x1 - x0), np.uint8)
        self.fill(tmp, [g], 1, origin=(x0, y0))
        crop = canvas[y0:y1, x0:x1]
        np.putmask(crop, tmp > 0, np.minimum(crop, np.uint8(round(factor * 255))))


def _noise(rng, shape, sigma: float) -> np.ndarray:
    """Unit-variance Gaussian-filtered noise. sigma is in pixels; large scales use a coarse grid."""
    h, w = shape
    d = max(1, int(sigma // 3))
    z = rng.standard_normal((-(-h // d), -(-w // d)), dtype=np.float32)
    if sigma / d > 0.4:
        z = cv2.GaussianBlur(z, (0, 0), sigma / d, borderType=cv2.BORDER_REFLECT)
    if d > 1:
        z = cv2.resize(z, (w, h), interpolation=cv2.INTER_LINEAR)
    z -= z.mean()
    z /= z.std() + 1e-6
    return z


def _uni(rng, rng_pair) -> float:
    return float(rng.uniform(rng_pair[0], rng_pair[1]))


def _choice(rng, weights: dict):
    keys = list(weights)
    p = np.array([weights[k] for k in keys], float)
    return keys[int(rng.choice(len(keys), p=p / p.sum()))]


# ------------------------------------------------------------------ geometry helpers


def _frame(cl: LineString, s: float):
    length = cl.length
    s = min(max(s, 0.0), length)
    p = cl.interpolate(s)
    a = cl.interpolate(max(s - 0.05, 0.0))
    b = cl.interpolate(min(s + 0.05, length))
    t = np.array([b.x - a.x, b.y - a.y])
    t = t / (np.linalg.norm(t) + 1e-12)
    return np.array([p.x, p.y]), t, np.array([-t[1], t[0]])


def _offset(cl: LineString, d: float) -> LineString:
    """Offset curve along n = (-ty, tx), oriented like cl."""
    if abs(d) < 1e-9:
        return cl
    o = cl.offset_curve(d, quad_segs=8, join_style="round")
    if o.geom_type != "LineString":
        parts = [g for g in getattr(o, "geoms", []) if g.geom_type == "LineString"]
        o = max(parts, key=lambda g: g.length)
    c0 = np.array(cl.coords[0])
    if np.linalg.norm(np.array(o.coords[0]) - c0) > np.linalg.norm(np.array(o.coords[-1]) - c0):
        o = LineString(list(o.coords)[::-1])
    return o


def _band(cl: LineString, d0: float, d1: float) -> Polygon:
    left, right = _offset(cl, d0), _offset(cl, d1)
    return Polygon(list(left.coords) + list(right.coords)[::-1]).buffer(0)


def _rect(cl: LineString, s_a: float, s_b: float, d0: float, d1: float) -> Polygon:
    """Rectangle spanning arc length s_a..s_b and offsets d0..d1, from the frame at the middle."""
    sm = 0.5 * (s_a + s_b)
    p, t, n = _frame(cl, sm)
    h = 0.5 * abs(s_b - s_a)
    pts = [p + t * sg * h + n * d for sg, d in ((-1, d0), (-1, d1), (1, d1), (1, d0))]
    return Polygon(pts)


def _blob(rng, centre, r: float, rough: float = 0.25, n: int = 28) -> Polygon:
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    rad = np.ones(n)
    for h in (2, 3, 5):
        rad += rough / h * rng.uniform(0.3, 1.0) * np.cos(h * th + rng.uniform(0, 2 * np.pi))
    rad += rng.normal(0, rough * 0.15, n)
    r_ = r * np.clip(rad, 0.4, None)
    return Polygon(np.c_[centre[0] + r_ * np.cos(th), centre[1] + r_ * np.sin(th)]).buffer(0)


# ------------------------------------------------------------------ scene layout


@dataclass
class Strip:
    kind: str  # drive or cycle
    w: float
    dir: int  # +1 travels along +t
    d0: float = 0.0
    d1: float = 0.0
    extra: bool = False  # motorway merge or exit lane


@dataclass
class Road:
    cls: str
    cl: LineString
    strips: list
    role: str  # main or minor
    lane_w: float
    poly: Polygon | None = None
    concrete: bool = False

    @property
    def d_left(self) -> float:
        return self.strips[0].d0

    @property
    def d_right(self) -> float:
        return self.strips[-1].d1


@dataclass
class Arm:
    ri: int
    sign: int  # +1: approach lanes travel along +t (start arm), -1: along -t (end arm)
    s_edge: float
    role: str

    @property
    def up(self) -> int:  # arc-length direction away from the junction
        return -1 if self.sign > 0 else 1


@dataclass
class Scene:
    kind: str
    roads: list
    arms: list
    junction: Polygon | None
    surface: Polygon
    S: float
    info: dict = field(default_factory=dict)


def _make_road(rng, cls: str, cl: LineString, role: str) -> Road:
    sp = SPEC[cls]
    w = _uni(rng, sp["lane_w"])
    strips: list[Strip] = []
    if cls == "motorway":
        n = int(rng.integers(sp["n_lanes"][0], sp["n_lanes"][1] + 1))
        strips = [Strip("drive", w, 1) for _ in range(n)]
        if rng.random() < sp["p_extra_lane"]:
            ex = Strip("drive", w, 1, extra=True)
            strips = [ex, *strips] if rng.random() < 0.5 else [*strips, ex]
        d = -sum(s.w for s in strips) / 2
    else:
        nd = 1 if (cls == "rural" or rng.random() < 0.65) else 2
        neg = [Strip("drive", w, -1) for _ in range(nd)]
        pos = [Strip("drive", w, 1) for _ in range(nd)]
        if cls == "urban" and rng.random() < sp["p_cycle"]:
            wc = _uni(rng, sp["cycle_w"])
            sides = [(-1,), (1,), (-1, 1)][int(rng.choice(3, p=[0.2, 0.2, 0.6]))]
            if -1 in sides:
                neg = [Strip("cycle", wc, -1), *neg]
            if 1 in sides:
                pos = [*pos, Strip("cycle", wc, 1)]
        strips = neg + pos
        d = -sum(s.w for s in neg)
    for s in strips:
        s.d0, s.d1 = d, d + s.w
        d = s.d1
    road = Road(cls, cl, strips, role, w)
    road.poly = _band(cl, road.d_left, road.d_right)
    return road


def _line_through(c, ang, length) -> LineString:
    t = np.array([math.cos(ang), math.sin(ang)])
    return LineString([c - t * length, c + t * length])


def _arc(rng, S, ang, radius, centre) -> LineString:
    sg = 1.0 if rng.random() < 0.5 else -1.0
    n = np.array([-math.sin(ang), math.cos(ang)])
    c0 = centre + sg * radius * n
    v0 = centre - c0
    span = min(2.6 * S / radius, 2.2)
    ph = np.linspace(-span / 2, span / 2, max(int(span * radius / 0.25), 8))
    cs, sn = np.cos(ph), np.sin(ph)
    pts = np.c_[c0[0] + v0[0] * cs - v0[1] * sn, c0[1] + v0[0] * sn + v0[1] * cs]
    return LineString(pts)


def _arms_for(roads, ri_other_pairs) -> list[Arm]:
    arms = []
    for ri, oi in ri_other_pairs:
        road, other = roads[ri], roads[oi]
        inter = road.cl.intersection(other.poly)
        coords = [c for g in getattr(inter, "geoms", [inter]) for c in g.coords]
        if not coords:
            continue
        s_vals = [road.cl.project(Point(c)) for c in coords]
        s_min, s_max = min(s_vals), max(s_vals)
        if s_min > 1.0:
            arms.append(Arm(ri, 1, s_min, road.role))
        if road.cl.length - s_max > 1.0:
            arms.append(Arm(ri, -1, s_max, road.role))
    return arms


def _build_scene(rng, cfg: dict, S: float) -> Scene:
    names = list(cfg["layout"])
    p = np.array([cfg["layout"][k] for k in names], float)
    kind = names[int(rng.choice(len(names), p=p / p.sum()))]
    centre = np.array([S / 2, S / 2])
    big = 1.7 * S
    for _ in range(40):
        ang = float(rng.uniform(0, 2 * np.pi))
        nrm = np.array([-math.sin(ang), math.cos(ang)])
        c = centre + nrm * rng.uniform(-0.2, 0.2) * S
        cls = "motorway" if kind == "motorway" else _choice(rng, cfg["class_probs"])
        info: dict = {"angle": ang}
        arms, junction = [], None
        if kind in ("straight", "motorway"):
            roads = [_make_road(rng, cls, _line_through(c, ang, big), "main")]
        elif kind == "curve":
            radius = float(rng.uniform(30, 300))
            info["radius"] = radius
            roads = [_make_road(rng, cls, _arc(rng, S, ang, radius, c), "main")]
        else:
            main = _make_road(rng, cls, _line_through(c, ang, big), "main")
            t = np.array([math.cos(ang), math.sin(ang)])
            pj = c + t * rng.uniform(-0.15, 0.15) * S
            a2 = (
                ang
                + math.pi / 2 * (1 if rng.random() < 0.5 else -1)
                + math.radians(rng.uniform(-12, 12))
            )
            u = np.array([math.cos(a2), math.sin(a2)])
            if kind == "t_junction":
                cl2 = LineString([pj + u * big, pj])
            else:
                cl2 = LineString([pj - u * big, pj + u * big])
            roads = [main, _make_road(rng, cls, cl2, "minor")]
            junction = roads[0].poly.intersection(roads[1].poly).buffer(0.05)
            pairs = [(0, 1), (1, 0)]
            arms = _arms_for(roads, pairs)
            info["junction_at"] = [float(pj[0]), float(pj[1])]
        union = unary_union([r.poly for r in roads])
        if junction is not None:
            rad = float(rng.uniform(4, 8) if cls == "urban" else rng.uniform(6, 10))
            info["corner_radius"] = rad
            union = union.buffer(rad, join_style="round").buffer(-rad, join_style="round")
        frac = union.intersection(box(0, 0, S, S)).area / (S * S)
        if frac >= 0.08:
            info["road_fraction"] = float(frac)
            return Scene(kind, roads, arms, junction, union, S, info)
    raise RuntimeError("no valid layout found")


# ------------------------------------------------------------------ markings


@dataclass
class Marks:
    paint: list = field(default_factory=list)  # (cat, [polygons], transverse)
    zebras: list = field(default_factory=list)
    centres: list = field(default_factory=list)  # centre curves of longitudinal lines
    info: list = field(default_factory=list)


def _dash_polys(rng, cur: LineString, width, pattern, S):
    if pattern is None:
        return [cur.buffer(width / 2, cap_style="flat", join_style="round")]
    dash, gap = pattern
    out, s, length = [], -float(rng.uniform(0, dash + gap)), cur.length
    while s < length:
        a, b = max(s, 0.0), min(s + dash, length)
        if b - a > 0.05:
            seg = substring(cur, a, b)
            x0, y0, x1, y1 = seg.bounds
            if x1 > -1 and y1 > -1 and x0 < S + 1 and y0 < S + 1:
                out.append(seg.buffer(width / 2, cap_style="flat", join_style="round"))
        s += dash + gap
    return out


def _arrow_poly(rng, kind: str, L: float) -> Polygon:
    """Arrow in local coordinates: forward +x, right-of-travel +y, centred on the origin."""
    ws = float(rng.uniform(0.15, 0.25))
    hw = float(rng.uniform(0.6, 1.0))
    hl = 0.25 * L
    th = math.radians(float(rng.uniform(45, 90)))
    parts = []

    def shaft(pts):
        parts.append(LineString(pts).buffer(ws / 2, cap_style="flat", join_style="round"))

    def head(tip, d):
        tip, d = np.array(tip), np.array(d)
        nrm = np.array([-d[1], d[0]])
        base = tip - d * hl
        parts.append(Polygon([tip, base + nrm * hw / 2, base - nrm * hw / 2]))

    straight = kind in ("straight", "straight_left", "straight_right")
    sides = {
        "left": [-1],
        "right": [1],
        "straight_left": [-1],
        "straight_right": [1],
        "left_right": [-1, 1],
        "straight": [],
    }[kind]
    tail = np.array([-L / 2, 0.0])
    if straight:
        tip = np.array([L / 2, 0.0])
        shaft([tail, tip - np.array([hl * 0.9, 0.0])])
        head(tip, (1, 0))
        bend = tail + np.array([0.4 * L, 0.0])
    else:
        bend = tail + np.array([0.5 * L, 0.0])
        shaft([tail, bend])
    lb = min(0.45 * L, 0.8 / math.sin(th))
    for sg in sides:
        d = np.array([math.cos(th), sg * math.sin(th)])
        tip = bend + d * lb
        shaft([bend, tip - d * hl * 0.9])
        head(tip, d)
    return unary_union(parts).buffer(0)


def _to_scene(geom, c, f):
    n = np.array([-f[1], f[0]])
    return affinity.affine_transform(geom, [f[0], n[0], f[1], n[1], c[0], c[1]])


def _arrow_kind(rng, rank: int, n: int) -> str:
    if n == 1:
        return _choice(
            rng,
            {
                "straight": 0.3,
                "left": 0.15,
                "right": 0.15,
                "straight_left": 0.15,
                "straight_right": 0.15,
                "left_right": 0.1,
            },
        )
    if rank == 0:
        return _choice(rng, {"left": 0.4, "straight_left": 0.3, "straight": 0.3})
    if rank == n - 1:
        return _choice(rng, {"right": 0.4, "straight_right": 0.3, "straight": 0.3})
    return "straight"


def _longitudinal(rng, road: Road, S: float, marks: Marks, clip) -> None:
    sp = SPEC[road.cls]
    strips, n = road.strips, len(road.strips)
    bounds = [strips[0].d0] + [s.d1 for s in strips]
    centre = _choice(rng, sp["centre"]) if road.cls != "motorway" else None
    edge = _choice(rng, sp["edge"]) if road.cls != "motorway" else "solid"
    cyc_div = "solid" if rng.random() < 0.5 else "dashed"
    specs = []
    for i, d in enumerate(bounds):
        if i in (0, n):
            s = strips[0] if i == 0 else strips[-1]
            if s.kind != "drive" or edge == "none":
                continue
            w = sp["edge_w"] if road.cls == "motorway" else sp["line_w"]
            din = d + (w / 2 + 0.08) * (1 if i == 0 else -1)
            specs.append(("edge", w, din, None, False))
            continue
        a, b = strips[i - 1], strips[i]
        if a.dir != b.dir:
            if centre == "none":
                continue
            pat = sp["centre_dash"] if centre == "dashed" else None
            specs.append(("centre_" + centre, sp["line_w"], d, pat, centre == "double"))
        elif "cycle" in (a.kind, b.kind):
            pat = sp["cycle_div_dash"] if cyc_div == "dashed" else None
            specs.append(("cycle_divider", sp["cycle_div_w"], d, pat, False))
        elif a.extra or b.extra:
            specs.append(("block", sp["block"]["width"], d, sp["block"]["dash"], False))
        elif road.cls == "motorway":
            specs.append(("lane_line", sp["line_w"], d, sp["lane_dash"], False))
        else:
            specs.append(("lane_line", sp["line_w"], d, sp["sep_dash"], False))
    for kind, w, d, pat, dbl in specs:
        gap = sp.get("double_gap", 0.1)
        for dd in [d - (w + gap) / 2, d + (w + gap) / 2] if dbl else [d]:
            cur = _offset(road.cl, dd)
            polys = _dash_polys(rng, cur, w, pat, S)
            if clip is not None:
                polys = [p.difference(clip) for p in polys]
            marks.paint.append((CAT_LINE, polys, False))
            marks.centres.append(cur)
        marks.info.append({"kind": kind, "width": w, "offset": d, "pattern": pat})


def _build_marks(rng, scene: Scene, cfg: dict) -> Marks:
    mk, S = cfg["markings"], scene.S
    marks = Marks()
    zebra_clip = []
    for arm in scene.arms:
        road = scene.roads[arm.ri]
        sp = SPEC[road.cls]
        appr = [s for s in road.strips if s.kind == "drive" and s.dir == arm.sign]
        if not appr:
            continue
        u, cl = arm.up, road.cl
        d0, d1 = min(s.d0 for s in appr), max(s.d1 for s in appr)
        minor = arm.role == "minor"
        zebra = False
        if road.cls == "urban":
            zebra = rng.random() < (mk["p_zebra_minor"] if minor else mk["p_zebra_major"])
        x = 0.8
        rec = {"arm": [arm.ri, arm.sign], "zebra": zebra}
        if zebra:
            zl = _uni(rng, sp["zebra"]["length"])
            za, zb = arm.s_edge + u * 1.5, arm.s_edge + u * (1.5 + zl)
            rect = _rect(cl, za, zb, road.d_left, road.d_right)
            marks.zebras.append(rect)
            zebra_clip.append((arm.ri, rect.buffer(0.3)))
            st, gp = sp["zebra"]["stripe"], sp["zebra"]["gap"]
            width = road.d_right - road.d_left
            k = int((width + gp) // (st + gp))
            d = road.d_left + (width - (k * st + (k - 1) * gp)) / 2
            stripes = []
            for _ in range(k):
                stripes.append(_rect(cl, za, zb, d, d + st))
                d += st + gp
            marks.paint.append((CAT_ZEBRA, stripes, True))
            x = 1.5 + zl + 0.8
        if minor:
            r = rng.random()
            if r < mk["p_stop"]:
                w = _uni(rng, sp["stop_w"])
                a, b = arm.s_edge + u * x, arm.s_edge + u * (x + w)
                marks.paint.append((CAT_STOP, [_rect(cl, a, b, d0, d1)], True))
                x += w + 0.3
                rec["stop"] = w
            elif r < mk["p_stop"] + mk["p_shark"]:
                sh = sp["shark"]
                bs, gp, h = sh["base"], sh["gap"], sh["height"]
                k = int((d1 - d0 + gp) // (bs + gp))
                d = d0 + ((d1 - d0) - (k * bs + (k - 1) * gp)) / 2
                tris = []
                for _ in range(k):
                    pa, _ta, na = _frame(cl, arm.s_edge + u * x)
                    pb, _, _ = _frame(cl, arm.s_edge + u * (x + h))
                    tris.append(Polygon([pa + na * d, pa + na * (d + bs), pb + na * (d + bs / 2)]))
                    d += bs + gp
                marks.paint.append((CAT_SHARK, tris, False))
                x += h + 0.3
                rec["shark"] = h
        if rng.random() < mk["p_arm_arrows"]:
            L = sp["arrow_len"]
            sa = arm.s_edge + u * (x + _uni(rng, (5.0, 25.0)) + L / 2)
            order = sorted(appr, key=lambda s: abs(s.d0 + s.d1))
            polys = []
            for rank, st_ in enumerate(order):
                kind = _arrow_kind(rng, rank, len(order))
                polys.append(_place_arrow(rng, road, st_, sa, kind, L))
            marks.paint.append((CAT_ARROW, polys, False))
            rec["arrows"] = len(polys)
        marks.info.append(rec)
    if scene.kind in ("straight", "curve", "motorway"):
        road = scene.roads[0]
        p = mk["p_arrow_motorway"] if road.cls == "motorway" else mk["p_arrow_plain"]
        if rng.random() < p:
            drives = [s for s in road.strips if s.kind == "drive"]
            polys = []
            for _ in range(int(rng.integers(1, 3))):
                st_ = drives[int(rng.integers(len(drives)))]
                for _try in range(10):
                    s = float(rng.uniform(0, road.cl.length))
                    c, _, _ = _frame(road.cl, s)
                    if 2 < c[0] < S - 2 and 2 < c[1] < S - 2:
                        break
                kind = (
                    "straight"
                    if road.cls == "motorway" and rng.random() < 0.8
                    else _arrow_kind(rng, 0, 1)
                )
                polys.append(_place_arrow(rng, road, st_, s, kind, SPEC[road.cls]["arrow_len"]))
            marks.paint.append((CAT_ARROW, polys, False))
            marks.info.append({"plain_arrows": len(polys)})
    for ri, road in enumerate(scene.roads):
        clip = [scene.junction] if scene.junction is not None else []
        clip += [g for i, g in zebra_clip if i == ri]
        _longitudinal(rng, road, S, marks, unary_union(clip) if clip else None)
    return marks


def _place_arrow(rng, road: Road, strip: Strip, s: float, kind: str, L: float) -> Polygon:
    c, t, n = _frame(road.cl, s)
    centre = c + n * (strip.d0 + strip.d1) / 2
    return _to_scene(_arrow_poly(rng, kind, L), centre, t * strip.dir)


# ------------------------------------------------------------------ occluders


_PALETTE = {
    "white": (235, 235, 235),
    "black": (25, 25, 28),
    "grey": (110, 112, 118),
    "silver": (180, 184, 190),
    "blue": (30, 60, 130),
    "red": (160, 30, 35),
}


def _vehicle(rng, kind: str, c, f):
    if kind == "car":
        L, W = rng.uniform(4.2, 4.9), rng.uniform(1.7, 1.9)
    elif kind == "van":
        L, W = rng.uniform(5.0, 6.0), 2.0
    else:
        L, W = rng.uniform(12, 16), 2.5
    r = 0.25 if kind == "car" else 0.15
    col = np.array(_PALETTE[rng.choice(list(_PALETTE))], float) + rng.normal(0, 4, 3)
    body = box(-L / 2 + r, -W / 2 + r, L / 2 - r, W / 2 - r).buffer(r, quad_segs=3)
    light = np.clip(col * 1.12 + 14, 0, 255)
    dark = np.array([28.0, 34.0, 44.0])
    if kind == "truck":
        cargo_col = np.array(_PALETTE[rng.choice(["white", "grey", "silver", "blue"])], float)
        parts = [
            (box(-L / 2 + 0.1, -W / 2 + 0.1, L / 2 - 3.2, W / 2 - 0.1), np.clip(cargo_col, 0, 255)),
            (box(L / 2 - 2.6, -W / 2 + 0.25, L / 2 - 2.0, W / 2 - 0.25), light),
            (box(L / 2 - 2.0, -W / 2 + 0.2, L / 2 - 1.3, W / 2 - 0.2), dark),
        ]
    else:
        roof = box(-0.30 * L, -W / 2 + 0.2, 0.15 * L, W / 2 - 0.2).buffer(0.1)
        parts = [
            (roof, light),
            (box(0.15 * L, -W / 2 + 0.2, 0.28 * L, W / 2 - 0.2), dark),
            (box(-0.38 * L, -W / 2 + 0.25, -0.30 * L, W / 2 - 0.25), dark),
        ]
    shapes = [(body, np.clip(col, 0, 255)), *parts]
    return [(_to_scene(g, c, f), tuple(int(v) for v in k)) for g, k in shapes], kind, (L, W)


def _place_vehicles(rng, scene: Scene, cfg: dict, hooks: dict) -> list:
    occ = cfg["occ"]
    S = scene.S
    placed: list = []
    taken: list[Polygon] = []
    n = int(rng.integers(0, occ["max_vehicles"] + 1))
    forced = None
    if hooks.get("vehicle_on_line"):
        forced = hooks["_centres"] or None
        n = max(n, 1) if forced else n
    for i in range(n):
        kind = _choice(rng, occ["vehicle_types"])
        for _ in range(15):
            if i == 0 and forced:
                sb = box(0, 0, S, S)
                part = max(forced, key=lambda g: g.intersection(sb).area).intersection(sb)
                rect = np.array(part.minimum_rotated_rectangle.exterior.coords)
                e1, e2 = rect[1] - rect[0], rect[2] - rect[1]
                f = e1 if np.linalg.norm(e1) >= np.linalg.norm(e2) else e2
                f = f / (np.linalg.norm(f) + 1e-12)
                c = np.array([part.centroid.x, part.centroid.y])
                forced = None
            else:
                road = scene.roads[int(rng.integers(len(scene.roads)))]
                drives = [s for s in road.strips if s.kind == "drive"]
                st = drives[int(rng.integers(len(drives)))]
                s = float(rng.uniform(0, road.cl.length))
                cc, t, nn = _frame(road.cl, s)
                c = cc + nn * ((st.d0 + st.d1) / 2 + rng.uniform(-0.2, 0.2))
                f = t * st.dir
                if not (-2 < c[0] < S + 2 and -2 < c[1] < S + 2):
                    continue
            shapes, kind_, _dims = _vehicle(rng, kind, c, f)
            body = shapes[0][0]
            check = i > 0 or not hooks.get("vehicle_on_line")
            if check and (
                not body.within(scene.surface)
                or (scene.junction is not None and body.intersects(scene.junction))
            ):
                continue
            if any(body.intersects(t_) for t_ in taken):
                continue
            taken.append(body)
            placed.append(
                {"kind": kind_, "centre": c.tolist(), "heading": f.tolist(), "shapes": shapes}
            )
            break
    return placed


def _place_crowns(rng, scene: Scene, cfg: dict) -> list:
    n = int(rng.integers(0, cfg["occ"]["max_trees"] + 1))
    out = []
    for _ in range(n):
        road = scene.roads[int(rng.integers(len(scene.roads)))]
        s = float(rng.uniform(0, road.cl.length))
        side = 1 if rng.random() < 0.5 else -1
        r = float(rng.uniform(2, 6))
        c, _, nn = _frame(road.cl, s)
        edge = road.d_right if side > 0 else road.d_left
        centre = c + nn * (edge + side * r * rng.uniform(-0.2, 0.9))
        out.append((centre, r))
    return out


# ------------------------------------------------------------------ background


def _proc_background(rng, px: int, gsd: float) -> np.ndarray:
    grass = np.array([rng.uniform(55, 100), rng.uniform(90, 140), rng.uniform(40, 75)])
    soil = np.array([rng.uniform(110, 150), rng.uniform(95, 125), rng.uniform(70, 95)])
    mix = 1 / (1 + np.exp(-1.6 * _noise(rng, (px, px), 3.0 / gsd)))
    bg = grass * (1 - mix[..., None]) + soil * mix[..., None]
    bg += (8 * _noise(rng, (px, px), 0.12 / gsd) + 6 * _noise(rng, (px, px), 0.8 / gsd))[
        ..., None
    ] * np.array([1.0, 1.0, 0.8])
    bg += 5 * rng.standard_normal((px, px, 1), dtype=np.float32)
    return bg.astype(np.float32)


class BackgroundPool:
    """Windows of px x px from JPEG images listed in a CSV with columns image, x, y."""

    def __init__(self, csv: Path | str, px: int = 512):
        self.csv = Path(csv)
        self.px = int(px)
        self.table = pd.read_csv(self.csv)
        for col in ("image", "x", "y"):
            if col not in self.table:
                raise ValueError(f"{self.csv}: missing column {col}")
        self._cache: dict[str, np.ndarray] = {}

    def row(self, seed: int) -> int:
        return int(np.random.default_rng([int(seed), 7919]).integers(len(self.table)))

    def window(self, seed: int) -> np.ndarray:
        r = self.table.iloc[self.row(seed)]
        path = Path(r["image"])
        path = path if path.is_absolute() else self.csv.parent / path
        key = str(path)
        if key not in self._cache:
            if len(self._cache) >= 4:
                self._cache.pop(next(iter(self._cache)))
            img = cv2.imread(key, cv2.IMREAD_COLOR)
            if img is None:
                raise FileNotFoundError(key)
            self._cache[key] = img[..., ::-1]
        x, y = int(r["x"]), int(r["y"])
        win = self._cache[key][y : y + self.px, x : x + self.px]
        if win.shape[:2] != (self.px, self.px):
            raise ValueError(f"window {x},{y} outside {path.name}")
        return np.ascontiguousarray(win)


# ------------------------------------------------------------------ rendering


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, Polygon):
        return None
    return o


def render_bytes(seed: int, cfg, background: np.ndarray | None = None):
    """Encoded image bytes, suffix, labels (5, px, px) uint8, and the sampled parameters."""
    c = as_dict(cfg)
    px, gsd = int(c["px"]), float(c["gsd"])
    sensor_on, tex_on, occ_on, wear_on = (c[k] for k in ("sensor", "textures", "occluders", "wear"))
    ss = int(c["supersample"]) if sensor_on else 1
    S = px * gsd
    n = px * ss
    mpp = gsd / ss
    hooks = dict(c.get("test_hooks") or {})
    rngs = [np.random.default_rng(s) for s in np.random.SeedSequence(int(seed)).spawn(8)]
    r_lay, r_mk, r_tex, r_wear, r_occ, r_sens, r_bg, r_misc = rngs
    R = _Raster(px, gsd, ss)
    P: dict = {"seed": int(seed), "px": px, "gsd": gsd, "supersample": ss}
    P["switches"] = {k: bool(c[k]) for k in ("textures", "occluders", "sensor", "wear")}

    scene = _build_scene(r_lay, c, S)
    P["layout"] = {
        "kind": scene.kind,
        **scene.info,
        "roads": [
            {
                "cls": r.cls,
                "role": r.role,
                "lane_width": r.lane_w,
                "strips": [[s.kind, s.w, s.dir, s.extra] for s in r.strips],
                "concrete": False,
            }
            for r in scene.roads
        ],
    }
    marks = _build_marks(r_mk, scene, c)
    P["markings"] = marks.info
    sun = float(r_misc.uniform(0, 2 * np.pi))
    sun_v = np.array([math.cos(sun), math.sin(sun)])
    P["sun_azimuth"] = sun

    # ---- label and paint canvases
    surf = np.zeros((n, n), np.uint8)
    R.fill(surf, [scene.surface], 1)
    cat = np.zeros((n, n), np.uint8)
    palpha = np.zeros((n, n), np.float32)
    pc = c["paint"]
    base_alpha = _uni(r_wear, pc["alpha"]) if wear_on else 1.0
    P["paint"] = {"base_alpha": base_alpha}
    order = {CAT_LINE: 0, CAT_ZEBRA: 1, CAT_SHARK: 2, CAT_STOP: 3, CAT_ARROW: 4}
    for ct, polys, _tv in sorted(marks.paint, key=lambda m: order[m[0]]):
        for g in polys:
            a = float(np.clip(base_alpha + r_wear.uniform(-0.1, 0.1), 0.05, 1)) if wear_on else 1.0
            R.fill(cat, [g], ct)
            R.fill(palpha, [g], a)
    zebra_l2 = np.zeros((n, n), np.uint8)
    R.fill(zebra_l2, marks.zebras, 1)
    transverse = np.isin(cat, (CAT_ZEBRA, CAT_STOP))

    # ---- appearance of the road layer
    cls0 = scene.roads[0].cls
    concrete = scene.kind == "motorway" and r_tex.random() < c["asphalt"]["p_concrete"]
    P["layout"]["roads"][0]["concrete"] = bool(concrete)
    grey = _uni(r_tex, c["asphalt"]["concrete_grey" if concrete else "grey"])
    tint = r_tex.uniform([-4, -3, -2], [4, 3, 5])
    asph = grey + tint
    red = np.array([r_tex.uniform(140, 170), r_tex.uniform(60, 80), r_tex.uniform(55, 75)])
    yellow = r_misc.random() < pc["p_yellow"]
    if yellow:
        pcol = np.array([r_tex.uniform(215, 235), r_tex.uniform(180, 200), r_tex.uniform(40, 80)])
    else:
        pcol = r_tex.uniform(225, 250, 3)
    P["asphalt"] = {"grey": float(grey), "tint": tint, "concrete": bool(concrete)}
    P["paint"].update({"yellow": bool(yellow), "colour": pcol})
    A = np.empty((n, n, 3), np.float32)
    A[:] = asph.astype(np.float32)
    tex = None
    if tex_on:
        tex = (
            3.5 * _noise(r_tex, (n, n), 0.06 / mpp)
            + 3.0 * _noise(r_tex, (n, n), 0.25 / mpp)
            + 4.0 * _noise(r_tex, (n, n), 1.0 / mpp)
        ).astype(np.float32)
        A += tex[..., None]
    cyc = np.zeros((n, n), np.uint8)
    cycle_polys = []
    for r in scene.roads:
        for s in r.strips:
            if s.kind == "cycle":
                g = _band(r.cl, s.d0, s.d1)
                cycle_polys.append(g.difference(scene.junction) if scene.junction else g)
    R.fill(cyc, cycle_polys, 1)
    sel = cyc > 0
    if sel.any():
        A[sel] = red.astype(np.float32) + (tex[sel][:, None] if tex is not None else 0)
    # lane tracks: wheel paths about 0.9 m either side of each driving lane centre
    wheel = np.zeros((n, n), np.uint8)
    track_polys = []
    if tex_on or wear_on:
        for r in scene.roads:
            for s in r.strips:
                if s.kind != "drive":
                    continue
                for sg in (-0.9, 0.9):
                    g = _offset(r.cl, (s.d0 + s.d1) / 2 + sg).buffer(
                        0.25, cap_style="flat", join_style="round"
                    )
                    track_polys.append(g.difference(scene.junction) if scene.junction else g)
        R.fill(wheel, track_polys, 1)
    P["textures"] = {}
    if tex_on:
        mul = np.ones((n, n), np.float32)
        add = np.zeros((n, n), np.float32)
        tr = cv2.GaussianBlur((wheel > 0).astype(np.float32), (0, 0), 0.12 / mpp)
        mul -= 0.10 * tr
        inside = scene.surface.intersection(box(0, 0, S, S))
        minx, miny, maxx, maxy = inside.bounds
        patches = []
        for _ in range(int(r_tex.integers(0, 5))):
            ctr = (r_tex.uniform(minx, maxx), r_tex.uniform(miny, maxy))
            g = _blob(r_tex, ctr, r_tex.uniform(0.5, 3.0), 0.2, 16)
            R.fill(add, [g], float(r_tex.choice([-15, -8, 8, 15])))
            patches.append(ctr)
        cracks = []
        for _ in range(int(r_tex.integers(0, 7))):
            p = np.array([r_tex.uniform(minx, maxx), r_tex.uniform(miny, maxy)])
            ang = r_tex.uniform(0, 2 * np.pi)
            pts = [p]
            for _s in range(int(r_tex.integers(3, 9))):
                ang += r_tex.normal(0, 0.5)
                pts.append(pts[-1] + r_tex.uniform(0.5, 1.2) * np.array([np.cos(ang), np.sin(ang)]))
            cracks.append(pts)
            pp = (np.array(pts) * R.k - 0.5) * _SCALE
            cv2.polylines(
                mul,
                [np.rint(pp).astype(np.int32).reshape(-1, 1, 2)],
                False,
                0.6,
                max(1, round(0.025 / mpp)),
                cv2.LINE_8,
                _SHIFT,
            )
        holes = 0
        for _ in range(int(r_tex.integers(0, 4))):
            r0 = scene.roads[int(r_tex.integers(len(scene.roads)))]
            dr = [s for s in r0.strips if s.kind == "drive"]
            st = dr[int(r_tex.integers(len(dr)))]
            cc, _, nn = _frame(r0.cl, float(r_tex.uniform(0, r0.cl.length)))
            ctr = cc + nn * (st.d0 + st.d1) / 2
            rad = r_tex.uniform(0.3, 0.4)
            e = (ctr * R.k - 0.5) * _SCALE
            cen = (round(e[0]), round(e[1]))
            cv2.circle(mul, cen, int(rad * R.k * _SCALE), 0.8, -1, cv2.LINE_8, _SHIFT)
            cv2.circle(
                mul,
                cen,
                int(rad * R.k * _SCALE),
                0.55,
                max(1, round(0.05 / mpp)),
                cv2.LINE_8,
                _SHIFT,
            )
            holes += 1
        joints = 0
        if concrete:
            r0, step = scene.roads[0], r_tex.uniform(4.5, 6.0)
            s = r_tex.uniform(0, step)
            while s < r0.cl.length:
                R.fill(mul, [_rect(r0.cl, s - 0.015, s + 0.015, r0.d_left, r0.d_right)], 0.8)
                s += step
                joints += 1
        A += add[..., None]
        A *= mul[..., None]
        del add, mul, tr
        P["textures"] = {
            "patches": len(patches),
            "cracks": len(cracks),
            "manholes": holes,
            "joints": joints,
        }
    # curb strip
    curb = np.zeros((n, n), np.uint8)
    curb_w = 0.0
    if cls0 == "urban" and r_misc.random() < c["background"]["p_curb"]:
        curb_w = _uni(r_misc, c["background"]["curb_width"])
        R.fill(curb, [scene.surface.buffer(curb_w).difference(scene.surface)], 1)
        csel = (curb > 0) & (surf == 0)
        A[csel] = r_misc.uniform(165, 200) + (tex[csel][:, None] if tex is not None else 0)
    P["curb_width"] = curb_w

    # ---- wear
    alpha = palpha
    if wear_on:
        fade = _uni(r_wear, pc["fade"])
        frac = _uni(r_wear, pc["removal"])
        rem = _uni(r_wear, pc["wheel_removal"])
        z = NormalDist().inv_cdf(1 - frac) if frac > 0 else 8.0
        nz = 0.6 * _noise(r_wear, (n, n), 0.25 / mpp) + 0.8 * _noise(r_wear, (n, n), 1.0 / mpp)
        alpha *= fade * np.clip((z - nz) * 3 + 0.5, 0, 1)
        n2 = _noise(r_wear, (n, n), 0.2 / mpp)
        zz = NormalDist().inv_cdf(rem)
        alpha[transverse & (wheel > 0) & (n2 < zz)] = 0
        del nz, n2
        P["wear"] = {"fade": fade, "removal": frac, "wheel_removal": rem}
    else:
        P["wear"] = {"fade": 1.0, "removal": 0.0, "wheel_removal": 0.0}
    psel = alpha > 0.002
    if psel.any():
        al = alpha[psel][:, None]
        pcv = pcol.astype(np.float32) + (0.6 * tex[psel][:, None] if tex is not None else 0)
        A[psel] = A[psel] * (1 - al) + pcv * al
    del tex

    # ---- occluders and shadows
    occ_rgb = np.zeros((n, n, 3), np.uint8)
    occ_a = np.zeros((n, n), np.uint8)
    shade = np.full((n, n), 255, np.uint8)
    bshade = np.full((n, n), 255, np.uint8)
    P["vehicles"], P["trees"], P["building_shadow"] = [], [], None
    if occ_on:
        hooks["_centres"] = [
            q for ct, ps, _ in marks.paint if ct == CAT_LINE for g in ps for q in _polys(g)
        ]
        vehicles = _place_vehicles(r_occ, scene, c, hooks)
        for v in vehicles:
            body = v["shapes"][0][0]
            off = sun_v * r_occ.uniform(0.5, 1.5)
            fac = float(r_occ.uniform(0.5, 0.7))
            R.shade(shade, unary_union([body, affinity.translate(body, *off)]).convex_hull, fac)
            for g, colr in v["shapes"]:
                R.fill(occ_rgb, [g], colr)
            R.fill(occ_a, [body], 1)
            P["vehicles"].append(
                {"kind": v["kind"], "centre": v["centre"], "heading": v["heading"], "shadow": fac}
            )
        for ctr, rad in _place_crowns(r_occ, scene, c):
            crown = _blob(r_occ, ctr, rad, 0.22, 36)
            off = sun_v * r_occ.uniform(2, 5)
            fac = float(r_occ.uniform(0.5, 0.7))
            R.shade(shade, unary_union([crown, affinity.translate(crown, *off)]).convex_hull, fac)
            x0, y0, x1, y1 = R.bbox(crown)
            if x1 <= x0 or y1 <= y0:
                P["trees"].append({"centre": ctr.tolist(), "radius": float(rad), "shadow": fac})
                continue
            m = np.zeros((y1 - y0, x1 - x0), np.uint8)
            R.fill(m, [crown], 1, origin=(x0, y0))
            h, w = m.shape
            green = np.array([r_occ.uniform(40, 70), r_occ.uniform(80, 120), r_occ.uniform(30, 60)])
            t_ = 0.6 * _noise(r_occ, (h, w), 0.12 / mpp) + 0.4 * _noise(r_occ, (h, w), 0.5 / mpp)
            gy, gx = np.mgrid[0:h, 0:w].astype(np.float32)
            grad = ((gx - w / 2) * -sun_v[0] + (gy - h / 2) * -sun_v[1]) / (rad / mpp)
            col = green[None, None, :] * (1 + 0.22 * t_[..., None] + 0.15 * grad[..., None])
            sl = (slice(y0, y1), slice(x0, x1))
            tgt = occ_rgb[sl].copy()
            tgt[m > 0] = np.clip(col[m > 0], 0, 255).astype(np.uint8)
            occ_rgb[sl] = tgt
            occ_a[sl] |= m
            P["trees"].append({"centre": ctr.tolist(), "radius": float(rad), "shadow": fac})
        if r_occ.random() < c["occ"]["p_building_shadow"]:
            d = r_occ.uniform(0, 2 * np.pi)
            dv = np.array([math.cos(d), math.sin(d)])
            tt = r_occ.uniform(-0.25, 0.25) * S
            ctr = np.array([S / 2, S / 2]) + dv * tt
            nv = np.array([-dv[1], dv[0]])
            big = 3 * S
            hp = Polygon(
                [
                    ctr + nv * big,
                    ctr - nv * big,
                    ctr - nv * big + dv * big,
                    ctr + nv * big + dv * big,
                ]
            )
            fac = float(r_occ.uniform(0.4, 0.6))
            R.shade(bshade, hp, fac)
            P["building_shadow"] = {"factor": fac, "direction": dv.tolist(), "offset": float(tt)}

    # ---- labels at supersampled resolution
    vis = (alpha >= 0.5) & (occ_a == 0)
    lab4 = [
        surf > 0,
        (cat == CAT_LINE) & vis,
        zebra_l2 > 0,
        np.isin(cat, (CAT_SHARK, CAT_STOP)) & vis,
        (cat == CAT_ARROW) & vis,
    ]
    labels = np.empty((5, px, px), np.uint8)
    for i, m in enumerate(lab4):
        f = m.astype(np.float32)
        labels[i] = (f if ss == 1 else cv2.resize(f, (px, px), interpolation=cv2.INTER_AREA)) >= 0.5

    # ---- composite at px
    def down(a):
        return a if ss == 1 else cv2.resize(a, (px, px), interpolation=cv2.INTER_AREA)

    ra = ((surf > 0) | (curb > 0)).astype(np.float32)
    A *= ra[..., None]
    road_rgb, road_a = down(A), down(ra)
    del A
    sm = c["sensor_model"]
    if sensor_on:
        sig = _uni(r_sens, sm["feather_sigma"])
        road_rgb = cv2.GaussianBlur(road_rgb, (0, 0), sig)
        road_a = cv2.GaussianBlur(road_a, (0, 0), sig)
    if background is None:
        bg = _proc_background(r_bg, px, gsd)
        P["background"] = "procedural"
    else:
        if background.shape != (px, px, 3) or background.dtype != np.uint8:
            raise ValueError(f"background must be ({px}, {px}, 3) uint8")
        bg = background.astype(np.float32)
        P["background"] = "image"
    img = bg * (1 - road_a[..., None]) + road_rgb
    img *= (down(shade).astype(np.float32) / 255)[..., None]
    oa = down(occ_a.astype(np.float32))
    img = img * (1 - oa[..., None]) + down(occ_rgb.astype(np.float32) * occ_a[..., None])
    img *= (down(bshade).astype(np.float32) / 255)[..., None]
    if sensor_on:
        blur, nsig = _uni(r_sens, sm["blur_sigma"]), _uni(r_sens, sm["noise_sigma"])
        q = round(_uni(r_sens, sm["jpeg_quality"]))
        img = cv2.GaussianBlur(img, (0, 0), blur)
        img += r_sens.normal(0, nsig, img.shape).astype(np.float32)
        P["sensor"] = {"blur_sigma": blur, "noise_sigma": nsig, "jpeg_quality": q}
        bgr = np.clip(np.rint(img), 0, 255).astype(np.uint8)[..., ::-1]
        ok, enc = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, q])
        suffix = ".jpg"
    else:
        P["sensor"] = None
        bgr = np.clip(np.rint(img), 0, 255).astype(np.uint8)[..., ::-1]
        ok, enc = cv2.imencode(".png", bgr)
        suffix = ".png"
    if not ok:
        raise RuntimeError("image encoding failed")
    return enc.tobytes(), suffix, labels, _jsonable(P)


def render(seed: int, cfg, background: np.ndarray | None = None):
    """Image (px, px, 3) uint8 as stored on disk, labels (5, px, px) uint8, and parameters."""
    data, _suffix, labels, params = render_bytes(seed, cfg, background)
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)[..., ::-1]
    return np.ascontiguousarray(img), labels, params


# ------------------------------------------------------------------ dataset writer


_POOLS: dict[str, BackgroundPool] = {}


def _pool(path: str | None, px: int) -> BackgroundPool | None:
    if not path:
        return None
    if path not in _POOLS:
        _POOLS[path] = BackgroundPool(path, px)
    return _POOLS[path]


def _atomic(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def _write_labels(path: Path, labels: np.ndarray) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with rasterio.open(
            tmp,
            "w",
            driver="GTiff",
            height=labels.shape[1],
            width=labels.shape[2],
            count=5,
            dtype="uint8",
            compress="deflate",
        ) as dst:
            dst.write(labels)
            for i, name in enumerate(LAYERS, 1):
                dst.set_band_description(i, name)
    tmp.replace(path)


def _scene_id(i: int) -> str:
    return f"s{i:06d}"


def _gen_one(args):
    out, i, cfg, backgrounds = args
    out = Path(out)
    seed = int(cfg["seed"]) * 1_000_003 + i
    pool = _pool(backgrounds, int(cfg["px"]))
    bg = pool.window(seed) if pool else None
    data, suffix, labels, params = render_bytes(seed, cfg, bg)
    _atomic(out / "images" / f"{_scene_id(i)}{suffix}", data)
    _write_labels(out / "labels" / f"{_scene_id(i)}.tif", labels)
    return i, params


def generate(
    out_dir: Path,
    n: int,
    cfg,
    workers: int = 8,
    force: bool = False,
    backgrounds: Path | None = None,
) -> pd.DataFrame:
    """Write n scenes. Existing scenes are skipped unless force."""
    out = Path(out_dir)
    c = as_dict(cfg)
    suffix = ".jpg" if c["sensor"] else ".png"
    settings = {"config": c, "backgrounds": str(backgrounds) if backgrounds else None}
    spath = out / "settings.json"
    if spath.exists() and not force:
        old = json.loads(spath.read_text())
        if old != json.loads(json.dumps(settings)):
            raise ValueError(f"{spath} differs from the requested config; use force to overwrite")
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    spath.write_text(json.dumps(settings, indent=1))
    ppath = out / "params.jsonl"
    known: dict[str, dict] = {}
    if ppath.exists() and not force:
        for line in ppath.read_text().splitlines():
            rec = json.loads(line)
            known[rec["id"]] = rec["params"]
    todo = [
        i
        for i in range(n)
        if force
        or _scene_id(i) not in known
        or not (out / "images" / f"{_scene_id(i)}{suffix}").exists()
        or not (out / "labels" / f"{_scene_id(i)}.tif").exists()
    ]
    tasks = [(str(out), i, c, str(backgrounds) if backgrounds else None) for i in todo]
    if workers > 1 and len(tasks) > 1:
        with cf.ProcessPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(_gen_one, tasks, chunksize=max(1, len(tasks) // (workers * 4))))
    else:
        results = [_gen_one(t) for t in tasks]
    for i, params in results:
        known[_scene_id(i)] = params
    ids = [_scene_id(i) for i in range(n)]
    ppath.write_text("".join(json.dumps({"id": s, "params": known[s]}) + "\n" for s in ids))
    df = pd.DataFrame(
        {
            "id": ids,
            "image": [f"images/{s}{suffix}" for s in ids],
            "mask": [f"labels/{s}.tif" for s in ids],
            "split": "train",
        }
    )
    df.to_csv(out / "manifest.csv", index=False)
    return df


# ------------------------------------------------------------------ gallery


def gallery(out_png: Path, cfg, n: int = 16, seed0: int = 0, backgrounds: Path | None = None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    c = as_dict(cfg)
    pool = _pool(str(backgrounds) if backgrounds else None, int(c["px"]))
    per_row = 4
    rows = -(-n // per_row)
    fig, axes = plt.subplots(
        rows, per_row * 2, figsize=(per_row * 4, rows * 2 + 0.6), squeeze=False
    )
    colours = {1: (1.0, 0.9, 0.0), 2: (0.0, 1.0, 1.0), 3: (1.0, 0.1, 0.1), 4: (1.0, 0.0, 1.0)}
    for k in range(rows * per_row):
        ax1, ax2 = axes[k // per_row, 2 * (k % per_row)], axes[k // per_row, 2 * (k % per_row) + 1]
        for ax in (ax1, ax2):
            ax.axis("off")
        if k >= n:
            continue
        seed = int(c["seed"]) * 1_000_003 + seed0 + k
        img, lab, params = render(seed, c, pool.window(seed) if pool else None)
        ov = img.astype(np.float32) / 255
        ov = np.where(lab[0][..., None] > 0, 0.65 * ov + 0.35 * 0.5, ov)
        for li, col in colours.items():
            ov = np.where(lab[li][..., None] > 0, 0.15 * ov + 0.85 * np.array(col), ov)
        ax1.imshow(img)
        ax2.imshow(ov)
        ax1.set_title(f"{seed0 + k} {params['layout']['kind']}", fontsize=6)
    handles = [Patch(color=(0.5, 0.5, 0.5), label="surface")] + [
        Patch(color=colours[i], label=name)
        for i, name in ((1, "line"), (2, "crossing"), (3, "stop"), (4, "arrow"))
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
