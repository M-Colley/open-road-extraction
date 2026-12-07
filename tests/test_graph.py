import math

import networkx as nx
import numpy as np
import pytest
from affine import Affine
from shapely.geometry import LineString

from orx.graph import apls, lines_to_graph, mask_to_graph, postprocess

IDENT = Affine.identity()


def _lines(*lines):
    return lines_to_graph([LineString(line) for line in lines])


def _network(dx=0.0, dy=0.0, second_road=True):
    roads = [[(0, 0), (200, 0)], [(100, -100), (100, 160)]]
    if second_road:
        roads.append([(0, 60), (200, 60)])
    return _lines(*[[(x + dx, y + dy) for x, y in r] for r in roads])


def _degrees(g):
    return sorted(d for _, d in g.degree())


def test_apls_identical_is_one():
    g = _network()
    assert apls(g, g) == pytest.approx(1.0)


def test_apls_empty_proposal_is_zero():
    assert apls(_network(), nx.MultiGraph()) == 0.0


def test_apls_empty_ground_truth_is_nan():
    assert math.isnan(apls(nx.MultiGraph(), _network()))


def test_apls_missing_road_between_zero_and_one():
    score = apls(_network(), _network(second_road=False))
    assert 0.0 < score < 1.0


def test_apls_shift_ordering():
    gt = _network()
    s2 = apls(gt, _network(dx=2.0, dy=2.0))
    s10 = apls(gt, _network(dx=10.0, dy=10.0))
    assert s2 > 0.9
    assert s10 < s2


def test_mask_to_graph_plus_sign():
    mask = np.zeros((101, 101), dtype=bool)
    mask[49:52, :] = True
    mask[:, 49:52] = True
    g = mask_to_graph(mask, IDENT)
    assert g.number_of_edges() == 4
    assert _degrees(g) == [1, 1, 1, 1, 4]
    expected = 50.0
    for _, _, d in g.edges(data=True):
        assert d["length"] == pytest.approx(expected, abs=2.0)
        assert d["geometry"].length == pytest.approx(d["length"])


def test_mask_to_graph_transform():
    mask = np.zeros((101, 101), dtype=bool)
    mask[49:52, :] = True
    mask[:, 49:52] = True
    t = Affine(0.6, 0, 1000.0, 0, -0.6, 2000.0)
    g = mask_to_graph(mask, t)
    junction = next(n for n, d in g.degree() if d == 4)
    assert g.nodes[junction]["x"] == pytest.approx(1000.0 + 0.6 * 50.5, abs=0.7)
    assert g.nodes[junction]["y"] == pytest.approx(2000.0 - 0.6 * 50.5, abs=0.7)
    for _, _, d in g.edges(data=True):
        assert d["length"] == pytest.approx(30.0, abs=1.3)


def test_mask_to_graph_empty_and_single_pixel():
    assert mask_to_graph(np.zeros((20, 20), dtype=bool), IDENT).number_of_edges() == 0
    one = np.zeros((20, 20), dtype=bool)
    one[10, 10] = True
    assert mask_to_graph(one, IDENT).number_of_edges() == 0


def test_mask_to_graph_isolated_pixels():
    # skan 0.13.1 raises a ValueError on a skeleton without adjacent pixels (jni/skan#90).
    mask = np.zeros((20, 20), dtype=bool)
    mask[5, 5] = mask[5, 10] = mask[15, 15] = True
    assert mask_to_graph(mask, IDENT).number_of_edges() == 0


def test_mask_to_graph_closed_loop():
    yy, xx = np.mgrid[:60, :60]
    r = np.hypot(yy - 30, xx - 30)
    g = mask_to_graph((r > 15) & (r < 18), IDENT)
    assert g.number_of_edges() == 1
    ((u, v),) = g.edges()
    assert u == v


def test_lines_to_graph_crossing():
    g = _lines([(0, 0), (10, 10)], [(0, 10), (10, 0)])
    assert g.number_of_nodes() == 5
    assert g.number_of_edges() == 4
    assert sum(d["length"] for _, _, d in g.edges(data=True)) == pytest.approx(
        2 * math.hypot(10, 10)
    )


def test_lines_to_graph_merges_close_endpoints():
    g = _lines([(0, 0), (10, 0)], [(10.005, 0), (20, 0)])
    assert g.number_of_nodes() == 3
    assert g.number_of_edges() == 2


def _prob(value=1.0, shape=(200, 200)):
    return np.full(shape, value, dtype=float)


def test_postprocess_spur_removed_long_branch_kept():
    # main road with a 3 m and a 30 m branch at different junctions
    g = _lines(
        [(0, 100), (200, 100)],
        [(50, 100), (50, 103)],
        [(150, 100), (150, 130)],
    )
    out = postprocess(g, _prob(), IDENT, simplify_m=0.1)
    lengths = sorted(round(d["length"]) for _, _, d in out.edges(data=True))
    assert lengths == [30, 50, 150]  # branch kept, spur gone, degree 2 node merged
    assert g.number_of_edges() == 5  # input is not mutated


def _gap_graph():
    return _lines([(10, 50), (60, 50)], [(68, 50), (120, 50)])


def test_postprocess_closes_collinear_gap():
    g = _gap_graph()
    out = postprocess(g, _prob(), IDENT)
    assert nx.number_connected_components(out) == 1
    assert out.number_of_edges() == 1
    assert out.number_of_nodes() == 2
    (_, _, d) = next(iter(out.edges(data=True)))
    assert d["length"] == pytest.approx(110.0, abs=0.1)


def test_postprocess_refuses_gap_without_support():
    g = _gap_graph()
    out = postprocess(g, _prob(0.0), IDENT)
    assert nx.number_connected_components(out) == 2


def test_postprocess_support_uses_mean_along_segment():
    g = _gap_graph()
    prob = _prob(0.0)
    prob[50, 60:69] = 1.0  # row 50 holds the road, columns 60 to 68 the gap
    assert nx.number_connected_components(postprocess(g, prob, IDENT)) == 1


def test_postprocess_refuses_gap_at_right_angle():
    # horizontal road ending at x=60 and a vertical road starting 8 m above its end
    g = _lines([(10, 50), (60, 50)], [(60, 58), (60, 120)])
    out = postprocess(g, _prob(), IDENT)
    assert nx.number_connected_components(out) == 2


def test_postprocess_simplifies_and_keeps_end_points():
    pts = [(x, 0.2 * math.sin(x)) for x in np.linspace(0, 50, 200)]
    g = _lines(pts)
    out = postprocess(g, _prob(), IDENT, simplify_m=1.0)
    (_, _, d) = next(iter(out.edges(data=True)))
    assert len(d["geometry"].coords) < 200
    assert d["geometry"].coords[0] == pytest.approx(pts[0])
    assert d["geometry"].coords[-1] == pytest.approx(pts[-1])
    assert d["length"] == pytest.approx(d["geometry"].length)


def test_apls_nan_when_no_ground_truth_path_reaches_min_length():
    from shapely.geometry import LineString

    from orx.graph import APLS_MIN_PATH_LENGTH, apls, lines_to_graph

    short = lines_to_graph([LineString([(0, 0), (APLS_MIN_PATH_LENGTH / 2, 0)])])
    assert np.isnan(apls(short, short))
    assert np.isnan(apls(short, nx.MultiGraph()))  # also with an empty proposal


def test_apls_kdtree_path_with_large_graphs():
    """insert_control_points builds a k-d tree for graphs above n_nodes_for_kd nodes."""
    from orx.graph import _to_apls_graph
    from orx.third_party.apls import apls as vendored

    g = _to_apls_graph(_network(), 0)
    out = vendored.insert_control_points(g, [], n_nodes_for_kd=1)[0]
    assert out.number_of_nodes() == g.number_of_nodes()
