"""Road graphs from masks and lines, the APLS metric, and graph post-processing.

All coordinates are projected coordinates in metres. A graph is an
``nx.MultiGraph``. Nodes carry ``x`` and ``y``. Edges carry ``geometry`` (a shapely
LineString running between the two end nodes) and ``length`` (metres).
"""

from __future__ import annotations

import contextlib
import io
import math

import affine
import networkx as nx
import numpy as np
import shapely
from scipy import ndimage as ndi
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from shapely.geometry import LineString
from skimage.morphology import skeletonize

# Nodes closer than this (metres) are one node in lines_to_graph.
NODE_MERGE_M = 0.01
# Weight key for shortest paths in the vendored APLS code.
APLS_WEIGHT = "length"
# Distance (m) between inserted control points on every ground truth and proposal edge.
APLS_LINESTRING_DELTA = 50
# Curvature threshold of create_graph_midpoints. A negative value disables the
# curvature test, so midpoints are inserted on every edge. Edges shorter than
# 0.75 * delta (37.5 m) still get none (second test in the vendored code).
APLS_IS_CURVED_EPS = -1.0
# Maximum distance (m) at which a control point snaps onto the other graph.
APLS_MAX_SNAP_DIST = 4
# Shortest path (m) that enters the score.
APLS_MIN_PATH_LENGTH = 10
# Reuse the node id of an existing node when a control point falls on it.
APLS_ALLOW_RENAMING = True
# The vendored code matches nodes of both graphs by id, so the id ranges must be disjoint.
_PROP_ID_OFFSET = 10**9
# Edge speed (m/s). The vendored code requires it to derive an unused travel time.
_SPEED_KEY = "inferred_speed_mps"
_SPEED_MPS = 1.0


def _graph_from_edges(coords_list, ends, node_xy) -> nx.MultiGraph:
    """Build a graph from edge coordinate arrays, node ids per edge and id to (x, y)."""
    g = nx.MultiGraph()
    for coords, (u, v) in zip(coords_list, ends, strict=True):
        coords = np.array(coords, dtype=float)
        coords[0], coords[-1] = node_xy[u], node_xy[v]
        geom = LineString(coords)
        if geom.length <= 0:
            continue
        for n in (u, v):
            if n not in g:
                g.add_node(n, x=float(node_xy[n][0]), y=float(node_xy[n][1]))
        g.add_edge(u, v, geometry=geom, length=float(geom.length))
    return g


def mask_to_graph(mask: np.ndarray, transform: affine.Affine) -> nx.MultiGraph:
    """Skeletonize a boolean mask and return its road graph in map coordinates."""
    import skan

    skel_img = skeletonize(np.asarray(mask, dtype=bool))
    # A skeleton without two adjacent pixels has no path. skan 0.13.1 raises a ValueError on such
    # a skeleton instead of returning no paths (jni/skan#90).
    if ndi.label(skel_img, structure=np.ones((3, 3)))[1] == skel_img.sum():
        return nx.MultiGraph()
    skel = skan.Skeleton(skel_img)
    if skel.n_paths == 0:
        return nx.MultiGraph()
    junction = np.zeros(skel_img.shape, dtype=bool)
    junction[tuple(skel.coordinates[skel.degrees >= 3].T)] = True
    labels, _ = ndi.label(junction, structure=np.ones((3, 3)))
    centroids = {i: np.mean(np.argwhere(labels == i), axis=0) for i in range(1, labels.max() + 1)}
    ids: dict = {}
    pix_xy: dict = {}
    paths, ends = [], []
    for i, idx in enumerate(skel.paths_list()):
        rc = skel.path_coordinates(i).astype(float)
        if len(rc) < 2:
            continue
        keys = []
        for j, pos in ((idx[0], 0), (idx[-1], -1)):
            lab = labels[tuple(skel.coordinates[j])]
            key = ("j", int(lab)) if lab > 0 else ("p", int(j))
            rc[pos] = centroids[lab] if lab > 0 else rc[pos]
            keys.append((key, rc[pos].copy()))
        (ku, _), (kv, _) = keys
        if ku == kv and len(rc) <= 3:
            continue
        for key, p in keys:
            ids.setdefault(key, len(ids))
            pix_xy[ids[key]] = p
        paths.append(rc)
        ends.append((ids[ku], ids[kv]))
    # pixel centres to map coordinates
    t = transform
    node_xy = {
        n: (t.a * (c + 0.5) + t.b * (r + 0.5) + t.c, t.d * (c + 0.5) + t.e * (r + 0.5) + t.f)
        for n, (r, c) in pix_xy.items()
    }
    coords_list = [
        np.column_stack(
            [
                t.a * (rc[:, 1] + 0.5) + t.b * (rc[:, 0] + 0.5) + t.c,
                t.d * (rc[:, 1] + 0.5) + t.e * (rc[:, 0] + 0.5) + t.f,
            ]
        )
        for rc in paths
    ]
    return _graph_from_edges(coords_list, ends, node_xy)


def lines_to_graph(lines) -> nx.MultiGraph:
    """Node LineStrings at their intersections and return the road graph."""
    parts = []
    for line in lines:
        parts.extend(shapely.get_parts(line))
    parts = [p for p in parts if isinstance(p, LineString) and p.length > 0]
    if not parts:
        return nx.MultiGraph()
    noded = shapely.get_parts(shapely.union_all(parts))
    segs = [np.asarray(s.coords) for s in noded if isinstance(s, LineString) and s.length > 0]
    if not segs:
        return nx.MultiGraph()
    pts = np.array([c for s in segs for c in (s[0], s[-1])])
    pairs = cKDTree(pts).query_pairs(NODE_MERGE_M, output_type="ndarray")
    adj = coo_array((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(pts), len(pts)))
    _, comp = connected_components(adj, directed=False)
    node_xy = {int(c): pts[comp == c].mean(axis=0) for c in np.unique(comp)}
    ends = [(int(comp[2 * i]), int(comp[2 * i + 1])) for i in range(len(segs))]
    return _graph_from_edges(segs, ends, node_xy)


def _to_apls_graph(g: nx.MultiGraph, offset: int) -> nx.MultiGraph:
    """Copy g with integer ids from offset, no isolated nodes, and the speed attribute."""
    mapping = {n: offset + i for i, n in enumerate(g.nodes)}
    out = nx.MultiGraph()
    for u, v, d in g.edges(data=True):
        for n in (u, v):
            if mapping[n] not in out:
                out.add_node(mapping[n], x=float(g.nodes[n]["x"]), y=float(g.nodes[n]["y"]))
        out.add_edge(
            mapping[u],
            mapping[v],
            geometry=d["geometry"],
            length=float(d["length"]),
            **{_SPEED_KEY: _SPEED_MPS},
        )
    return out


def apls(gt: nx.MultiGraph, prop: nx.MultiGraph) -> float:
    """APLS (Van Etten et al., 2018) of a proposal graph against a ground truth graph.

    Returns NaN without ground truth edges, and NaN when no ground truth path reaches
    APLS_MIN_PATH_LENGTH: no path enters the score. Upstream returns 0.0 in that case.
    Otherwise an empty proposal scores 0.0.
    """
    if gt.number_of_edges() == 0:
        return float("nan")
    from .third_party.apls import apls as _apls

    empty = prop.number_of_edges() == 0
    g = _to_apls_graph(gt, 0)
    # The ground truth path lengths do not depend on the proposal. An empty proposal is replaced
    # by the ground truth only to obtain them.
    p = _to_apls_graph(gt if empty else prop, _PROP_ID_OFFSET)
    with contextlib.redirect_stdout(io.StringIO()):
        out = _apls.make_graphs(
            g,
            p,
            weight=APLS_WEIGHT,
            linestring_delta=APLS_LINESTRING_DELTA,
            is_curved_eps=APLS_IS_CURVED_EPS,
            max_snap_dist=APLS_MAX_SNAP_DIST,
            allow_renaming=APLS_ALLOW_RENAMING,
        )
        if out is None:
            raise RuntimeError("vendored APLS make_graphs failed")
        gt_lengths = out[6]  # shortest path lengths between ground truth control points
        if not any(d >= APLS_MIN_PATH_LENGTH for row in gt_lengths.values() for d in row.values()):
            return float("nan")
        if empty:
            return 0.0
        c_tot, _, _ = _apls.compute_apls_metric(
            out[6], out[7], out[8], out[9], out[4], out[5], min_path_length=APLS_MIN_PATH_LENGTH
        )
    return float(c_tot)


def _coords_from(g: nx.MultiGraph, data: dict, start) -> np.ndarray:
    """Edge coordinates ordered so that the first point is nearest to node start."""
    coords = np.asarray(data["geometry"].coords)
    s = np.array([g.nodes[start]["x"], g.nodes[start]["y"]])
    if np.hypot(*(coords[0] - s)) <= np.hypot(*(coords[-1] - s)):
        return coords
    return coords[::-1]


def _remove_spurs(g: nx.MultiGraph, spur_m: float, max_passes: int = 5) -> None:
    for _ in range(max_passes):
        deg = dict(g.degree())
        rm = [
            (u, v, k)
            for u, v, k, d in g.edges(keys=True, data=True)
            if u != v and d["length"] < spur_m and (deg[u] == 1 or deg[v] == 1)
        ]
        if not rm:
            break
        g.remove_edges_from(rm)
        g.remove_nodes_from(list(nx.isolates(g)))


def _merge_degree2(g: nx.MultiGraph) -> None:
    changed = True
    while changed:
        changed = False
        for n in list(g.nodes):
            if n not in g or g.degree(n) != 2:
                continue
            edges = list(g.edges(n, data=True))
            if len(edges) != 2:  # self-loop
                continue
            (_, a, d1), (_, b, d2) = edges
            coords = np.vstack([_coords_from(g, d1, a), _coords_from(g, d2, n)[1:]])
            geom = LineString(coords)
            g.remove_node(n)
            g.add_edge(a, b, geometry=geom, length=float(geom.length))
            changed = True


def _outward(g: nx.MultiGraph, node, back_m: float = 5.0):
    """Unit vector pointing out of a degree 1 node, or None."""
    (_, _, d) = next(iter(g.edges(node, data=True)))
    line = LineString(_coords_from(g, d, node))
    back = line.interpolate(min(back_m, line.length))
    vec = np.array([g.nodes[node]["x"] - back.x, g.nodes[node]["y"] - back.y])
    norm = np.hypot(*vec)
    return vec / norm if norm > 0 else None


def _support(prob: np.ndarray, transform: affine.Affine, p, q) -> float:
    """Mean of prob sampled along the segment p to q, one sample per pixel."""
    px = math.sqrt(abs(transform.determinant))
    n = max(2, math.ceil(math.dist(p, q) / px) + 1)
    x = np.linspace(p[0], q[0], n)
    y = np.linspace(p[1], q[1], n)
    inv = ~transform
    col = np.floor(inv.a * x + inv.b * y + inv.c).astype(int)
    row = np.floor(inv.d * x + inv.e * y + inv.f).astype(int)
    row = np.clip(row, 0, prob.shape[0] - 1)
    col = np.clip(col, 0, prob.shape[1] - 1)
    return float(np.mean(prob[row, col]))


def _angle_deg(u: np.ndarray, v: np.ndarray) -> float:
    return math.degrees(math.acos(float(np.clip(np.dot(u, v), -1.0, 1.0))))


def _close_gaps(g, prob, transform, gap_m, angle_deg, support) -> None:
    ends = [n for n in g.nodes if g.degree(n) == 1]
    if len(ends) < 2:
        return
    xy = np.array([[g.nodes[n]["x"], g.nodes[n]["y"]] for n in ends])
    out = {n: _outward(g, n) for n in ends}
    pairs = cKDTree(xy).query_pairs(gap_m, output_type="ndarray")
    dist = np.hypot(*(xy[pairs[:, 0]] - xy[pairs[:, 1]]).T) if len(pairs) else []
    used: set = set()
    for i in np.argsort(dist, kind="stable") if len(pairs) else []:
        a, b = ends[pairs[i, 0]], ends[pairs[i, 1]]
        if a in used or b in used or out[a] is None or out[b] is None or dist[i] <= 0:
            continue
        direction = (xy[pairs[i, 1]] - xy[pairs[i, 0]]) / dist[i]
        if _angle_deg(out[a], direction) >= angle_deg:
            continue
        if _angle_deg(out[b], -direction) >= angle_deg:
            continue
        p, q = xy[pairs[i, 0]], xy[pairs[i, 1]]
        if _support(prob, transform, p, q) < support:
            continue
        geom = LineString([p, q])
        g.add_edge(a, b, geometry=geom, length=float(geom.length))
        used.update((a, b))


def postprocess(
    graph: nx.MultiGraph,
    prob: np.ndarray,
    transform: affine.Affine,
    spur_m: float = 10.0,
    gap_m: float = 15.0,
    angle_deg: float = 30.0,
    support: float = 0.1,
    simplify_m: float = 1.0,
) -> nx.MultiGraph:
    """Remove spurs, close gaps along the probability map, and simplify edges.

    Steps: (a) remove edges shorter than spur_m that end in a degree 1 node (up to 5 passes),
    then merge degree 2 nodes; (b) join degree 1 node pairs closer than gap_m when both
    outward directions are within angle_deg of the connecting direction and the mean
    probability along the new segment reaches support, nearest pairs first, each node once,
    then merge degree 2 nodes again; (c) simplify edge geometries with tolerance simplify_m.
    """
    g = graph.copy()
    g.remove_nodes_from(list(nx.isolates(g)))
    _remove_spurs(g, spur_m)
    _merge_degree2(g)
    _close_gaps(g, prob, transform, gap_m, angle_deg, support)
    _merge_degree2(g)
    for _, _, d in g.edges(data=True):
        geom = d["geometry"].simplify(simplify_m, preserve_topology=True)
        if len(geom.coords) >= 2 and geom.length > 0:
            d["geometry"] = geom
            d["length"] = float(geom.length)
    return g
