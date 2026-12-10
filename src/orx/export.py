"""E-B6 export (docs/preregistration.md, Phase 5, subsection "E-B6: lane-level geometry (H3d)"):
the lanes of the predicted layers of one 3 x 3 block group of the Dutch test blocks as a SUMO
network and an OpenDRIVE file.

The group holds the most Dutch T1 tiles, the first group in sort order on ties. One run (`export`
section of the matrix) predicts its blocks, and the lane model (`orx.lanes`) runs on the mosaic of
the predicted L0 and the skeleton paths of the predicted L1. The drivable OSM ways inside the
group, split at junctions and cut at the group border, form the segments. A segment takes the
median lane count (rounded half up), lane width, and carriageway width of its stations with
lanes. A segment without such stations takes one lane per direction at the default lane width of
netconvert. A two-way segment keeps at least one lane per direction, and an odd lane count gives
the extra lane to the direction of the way. When a segment keeps more lanes than its stations
show, its lane width is its carriageway width divided by its lane count.

netconvert builds the SUMO network and the OpenDRIVE file from plain XML nodes and edges in
WGS84 (`--proj.plain-geo`, projected to UTM), with its default junction shapes and turn
connections. It writes the SUMO edge id of every road into the OpenDRIVE file
(`--output.original-names`). The check reads the OpenDRIVE file with `netconvert
--opendrive-files` and compares the lane count of every exported edge with the lane counts of the
edges built from its road (`check_lanes`).

`orx ablate --matrix e_b6 --stage export` writes `data/lanes/export/`: `segments.gpkg`,
`stations.csv`, `export.nod.xml`, `export.edg.xml`, `export.net.xml`, `export.xodr`,
`reimport.net.xml`, `reimport_check.csv`, the two netconvert logs, and `check.json`.
"""

from __future__ import annotations

import itertools
import json
import logging
import math
import os
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
import shapely.ops
from omegaconf import DictConfig
from pyproj import Transformer

from orx.paths import data_dir

log = logging.getLogger(__name__)
VERSION = 2  # stored in check.json; an export of another version runs again


def sumo_home() -> Path:
    """The folder of the eclipse-sumo wheel, found without importing `sumo`. The import sets
    PROJ_LIB and PROJ_DATA for the whole process when both are unset (eclipse-sumo 1.29.0), and
    rasterio and pyproj then fail on the older PROJ database of the wheel."""
    import importlib.util

    spec = importlib.util.find_spec("sumo")
    if spec is None or not spec.submodule_search_locations:
        raise ModuleNotFoundError("the eclipse-sumo wheel is not installed")
    return Path(spec.submodule_search_locations[0])


def netconvert(*args, check: bool = True) -> subprocess.CompletedProcess:
    """The netconvert of the eclipse-sumo wheel, with its own SUMO_HOME. A SUMO_HOME of another
    SUMO installation would otherwise point netconvert to that installation's type maps. Without
    PROJ_LIB and PROJ_DATA, netconvert gets the PROJ data of the wheel, as the wheel's own
    launchers do."""
    home = sumo_home()
    exe = home / "bin" / "netconvert"
    env = {**os.environ, "SUMO_HOME": str(home)}
    if not env.get("PROJ_LIB") and not env.get("PROJ_DATA"):
        env["PROJ_LIB"] = env["PROJ_DATA"] = str(home / "data" / "proj")
    r = subprocess.run([str(exe), *map(str, args)], capture_output=True, text=True, env=env)
    if check and r.returncode != 0:
        raise RuntimeError(f"netconvert exited with {r.returncode}: {r.stderr.strip()[-2000:]}")
    return r


def export_dir() -> Path:
    return data_dir() / "lanes" / "export"


def choose_group() -> tuple[str, list[str]]:
    """The 3 x 3 block group with the most Dutch T1 tiles (first in sort order on ties) and its
    blocks."""
    from orx.analysis import track_b_blocks
    from orx.data.gold import load_cfg, root

    groups = track_b_blocks()
    tiles = pd.read_csv(root(load_cfg()) / "tiles.csv")
    counts = groups.reindex(tiles[tiles.country == "nl"].sheet).dropna().value_counts()
    best = sorted(counts[counts == counts.max()].index.astype(str))[0]
    return best, sorted(groups[groups.astype(str) == best].index)


def mosaic(preds: dict[str, np.ndarray], man: pd.DataFrame, block_m: float, gsd: float):
    """L0 and L1 of the predicted blocks pasted on one grid, with its upper left corner."""
    rows = man.set_index("id").loc[sorted(preds)]
    bx0, by1 = int(rows.bx.min()), int(rows.by.max())
    px = round(block_m / gsd)
    nx, ny = int(rows.bx.max()) - bx0 + 1, by1 - int(rows.by.min()) + 1
    l0, l1 = np.zeros((ny * px, nx * px), bool), np.zeros((ny * px, nx * px), bool)
    for tid, r in rows.iterrows():
        i, j = (by1 - int(r.by)) * px, (int(r.bx) - bx0) * px
        p = preds[tid]
        l0[i : i + px, j : j + px] = p[0]
        l1[i : i + px, j : j + px] = p[1]
    return l0, l1, bx0 * block_m, (by1 + 1) * block_m


def segments(g, square) -> pd.DataFrame:
    """The ways of an OsmGraph split at junctions and cut at `square`. The end nodes are OSM node
    ids, or `b<k>` where a segment meets the square border."""
    rows, border = [], {}

    def node(pt, osm_id) -> str:
        if osm_id is not None:
            return str(osm_id)
        key = (round(pt[0], 3), round(pt[1], 3))
        return border.setdefault(key, f"b{len(border)}")

    for w in g.ways.itertuples():
        nodes = list(w.nodes)
        inner = [k for k in range(1, len(nodes) - 1) if nodes[k] in g.junctions]
        cuts = [0, *inner, len(nodes) - 1]
        for a, b in itertools.pairwise(cuts):
            part_nodes = nodes[a : b + 1]
            line = shapely.LineString([g.xy[n] for n in part_nodes])
            ends = {tuple(np.round(g.xy[n], 3)): n for n in (part_nodes[0], part_nodes[-1])}
            clipped = line.intersection(square)
            for part in getattr(clipped, "geoms", [clipped]):
                if not isinstance(part, shapely.LineString) or part.length < 1.0:
                    continue
                c = shapely.get_coordinates(part)
                u = node(c[0], ends.get(tuple(np.round(c[0], 3))))
                v = node(c[-1], ends.get(tuple(np.round(c[-1], 3))))
                pieces = [(u, v, part)]
                if u == v:  # a closed segment splits at its midpoint
                    mid = f"m{len(rows)}"
                    half = part.length / 2
                    pieces = [
                        (u, mid, shapely.ops.substring(part, 0, half)),
                        (mid, v, shapely.ops.substring(part, half, part.length)),
                    ]
                for a_, b_, geom in pieces:
                    rows.append(
                        {
                            "way": f"{w.way}_{len(rows)}",
                            "osm_way": w.way,
                            "highway": w.highway,
                            "oneway": w.oneway,
                            "reverse": w.reverse,
                            "from_node": a_,
                            "to_node": b_,
                            "geometry": geom,
                        }
                    )
    cols = ["way", "osm_way", "highway", "oneway", "reverse", "from_node", "to_node", "geometry"]
    return pd.DataFrame(rows, columns=cols)


def segment_lanes(seg: pd.Series, meas: pd.DataFrame) -> dict:
    """Lanes of one segment from the measurements of its stations."""
    m = meas[meas.n >= 1]
    out = {"n_stations": len(meas), "n_measured": len(m)}
    if m.empty:
        f, b = (1, 0) if seg.oneway else (1, 1)
        nan = float("nan")
        return out | {"median_lanes": nan, "lanes_fwd": f, "lanes_bwd": b, "width_m": nan,
                      "carriageway_m": nan}  # fmt: skip
    n_med = math.floor(float(np.median(m.n)) + 0.5)
    w_med, c_med = float(np.median(m.w)), float(np.median(m.c))
    if seg.oneway:
        f, b = max(n_med, 1), 0
    else:
        total = max(n_med, 2)
        f, b = math.ceil(total / 2), total // 2
    width = c_med / (f + b) if f + b > n_med else w_med
    return out | {"median_lanes": n_med, "lanes_fwd": f, "lanes_bwd": b, "width_m": width,
                  "carriageway_m": c_med}  # fmt: skip


def plain_xml(segs: pd.DataFrame, crs: str, nod: Path, edg: Path) -> None:
    """Plain XML nodes and edges in WGS84. The forward edge follows the way, or runs against it
    for `oneway=-1`; a two-way segment adds the reverse edge `-<segment>`."""
    tf = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    nodes, edges = {}, ET.Element("edges")

    def lonlat(xy: np.ndarray) -> np.ndarray:
        return np.column_stack(tf.transform(xy[:, 0], xy[:, 1]))

    for s in segs.itertuples():
        c = lonlat(shapely.get_coordinates(s.geometry))
        nodes.setdefault(s.from_node, c[0])
        nodes.setdefault(s.to_node, c[-1])
        dirs = []
        if s.lanes_fwd:
            dirs.append((s.way, s.from_node, s.to_node, c, int(s.lanes_fwd)))
        if s.lanes_bwd:
            dirs.append((f"-{s.way}", s.to_node, s.from_node, c[::-1], int(s.lanes_bwd)))
        if s.reverse:  # oneway=-1: traffic runs against the way
            dirs = [(s.way, s.to_node, s.from_node, c[::-1], int(s.lanes_fwd))]
        for eid, a, b, pts, n in dirs:
            attrs = {"id": eid, "from": a, "to": b, "numLanes": str(n)}
            attrs["shape"] = " ".join(f"{x:.8f},{y:.8f}" for x, y in pts)
            if np.isfinite(s.width_m):
                attrs["width"] = f"{s.width_m:.2f}"
            ET.SubElement(edges, "edge", attrs)
    root = ET.Element("nodes")
    for nid, (x, y) in sorted(nodes.items()):
        ET.SubElement(root, "node", id=nid, x=f"{x:.8f}", y=f"{y:.8f}")
    ET.ElementTree(root).write(nod, encoding="utf-8", xml_declaration=True)
    ET.ElementTree(edges).write(edg, encoding="utf-8", xml_declaration=True)


def edge_lanes(net_path: Path) -> dict[str, int]:
    """The lane count of every normal edge of a SUMO network."""
    import sumolib

    net = sumolib.net.readNet(str(net_path))
    return {e.getID(): e.getLaneNumber() for e in net.getEdges() if e.getFunction() != "internal"}


def sumo_ids(xodr: Path) -> dict[str, str]:
    """Road id to SUMO edge id for the roads outside junctions of an OpenDRIVE file that
    netconvert wrote with `--output.original-names` (`userData` with code `sumoId`)."""
    out = {}
    for road in ET.parse(xodr).getroot().iter("road"):
        ud = road.find(".//userData[@code='sumoId']")
        if road.get("junction", "-1") == "-1" and ud is not None:
            out[road.get("id")] = ud.get("value")
    return out


def check_lanes(
    exported: dict[str, int], roads: dict[str, str], reimported: dict[str, int]
) -> pd.DataFrame:
    """For every exported edge, its OpenDRIVE road and the lane counts of the edges that
    `netconvert --opendrive-files` built from that road. The importer names the edge of the right
    lanes of road `<id>` `-<id>` and the edge of its left lanes `<id>`; further lane sections add
    a suffix after a dot. An edge keeps its lane count when its road yields at least one edge and
    every such edge has the exported lane count."""
    road_of = {v: k for k, v in roads.items()}
    built: dict[str, list[int]] = {}
    for eid, n in reimported.items():
        built.setdefault(eid.lstrip("-").split(".")[0], []).append(n)
    rows = []
    for eid, n in sorted(exported.items()):
        got = built.get(road_of.get(eid), [])
        rows.append(
            {"edge": eid, "lanes": n, "road": road_of.get(eid), "reimported_edges": len(got),
             "reimported_lanes": " ".join(map(str, got)),
             "kept": bool(got) and all(k == n for k in got)}
        )  # fmt: skip
    return pd.DataFrame(rows)


def run(m: DictConfig, force: bool = False, device: str | None = None) -> dict:
    """The `export` stage of `orx ablate`."""
    import geopandas as gpd

    from orx.config import load_config
    from orx.data import nl
    from orx.data.gold import load_cfg as gold_cfg
    from orx.data.layer_dataset import _source_root
    from orx.lanes import (
        Layers,
        measure_tile,
        osm_graph,
        overpass_elements,
        params,
        skeleton_lines,
        square_bounds,
        stations,
    )
    from orx.markings import predict_target

    out = export_dir()
    check_path = out / "check.json"
    if check_path.is_file() and not force:
        check = json.loads(check_path.read_text())
        if check.get("version") == VERSION:
            return check
    out.mkdir(parents=True, exist_ok=True)
    e, p = m.export, params(m)
    ncfg = nl.load_cfg()
    crs, gsd, bm = str(ncfg.crs), float(ncfg.gsd_m), nl.block_m(ncfg)
    group, blocks = choose_group()
    cfg = load_config(str(e.exp))
    seed, target, ckpt = int(e.seed), str(e.target), str(e.ckpt)
    preds = predict_target(cfg, seed, target, ids=blocks, ckpt=ckpt, device=device)
    src = {"root": cfg.data.root, "manifest": cfg.data.manifest}
    man = pd.read_csv(_source_root(DictConfig(src)) / cfg.data.manifest)
    l0, l1, x0, y1 = mosaic(preds, man, bm, gsd)
    square = shapely.box(x0, y1 - l0.shape[0] * gsd, x0 + l0.shape[1] * gsd, y1)
    bounds = square_bounds([square], float(m.lanes.margin_m))
    elements = overpass_elements(bounds, crs, gold_cfg().overpass_url, out / "overpass")
    g = osm_graph(elements, crs)
    segs = segments(g, square)
    seg_graph = type(g)(segs[["way", "highway", "geometry"]], g.junctions, g.xy)
    st = stations(seg_graph, pd.Series([square], index=[group]), p)
    layers = Layers(l0, x0, y1, gsd, skeleton_lines(l1, x0, y1, gsd))
    meas = st[["station", "way"]].merge(measure_tile(layers, st, p), on="station")
    meas.to_csv(out / "stations.csv", index=False, lineterminator="\n")
    lanes = pd.DataFrame([segment_lanes(s, meas[meas.way == s.way]) for s in segs.itertuples()])
    segs = pd.concat([segs, lanes], axis=1)
    gpd.GeoDataFrame(segs.drop(columns=["from_node", "to_node"]), crs=crs).to_file(
        out / "segments.gpkg", driver="GPKG"
    )
    nod, edg = out / "export.nod.xml", out / "export.edg.xml"
    plain_xml(segs, crs, nod, edg)
    net, xodr, re_net = out / "export.net.xml", out / "export.xodr", out / "reimport.net.xml"
    r1 = netconvert("--node-files", nod, "--edge-files", edg, "--proj.plain-geo", "--proj.utm",
                    "--output.original-names", "-o", net, "--opendrive-output", xodr)  # fmt: skip
    r2 = netconvert("--opendrive-files", xodr, "-o", re_net, check=False)
    (out / "netconvert.log").write_text(r1.stdout + r1.stderr, encoding="utf-8")
    (out / "reimport.log").write_text(r2.stdout + r2.stderr, encoding="utf-8")
    exported = edge_lanes(net)
    reimported = edge_lanes(re_net) if r2.returncode == 0 else {}
    kept = check_lanes(exported, sumo_ids(xodr), reimported)
    kept.to_csv(out / "reimport_check.csv", index=False, lineterminator="\n")
    check = {
        "version": VERSION,
        "group": group,
        "blocks": len(blocks),
        "exp": str(e.exp),
        "seed": int(e.seed),
        "segments": len(segs),
        "measured_segments": int((segs.n_measured > 0).sum()),
        "stations": len(st),
        "stations_with_lanes": int((meas.n >= 1).sum()),
        "edges": len(exported),
        "lanes": sum(exported.values()),
        "reimport_exit": r2.returncode,
        "reimport_errors": sum("Error" in ln for ln in r2.stderr.splitlines()),
        "reimported_edges": len(reimported),
        "reimported_lanes": sum(reimported.values()),
        "kept_lane_count": int(kept.kept.sum()),
        "netconvert_warnings": sum(ln.startswith("Warning") for ln in r1.stderr.splitlines()),
    }
    check["passed"] = bool(
        r2.returncode == 0
        and check["reimport_errors"] == 0
        and check["kept_lane_count"] == len(exported)
    )
    check_path.write_text(json.dumps(check, indent=2))
    log.info("export of %s: %s", group, check)
    return check
