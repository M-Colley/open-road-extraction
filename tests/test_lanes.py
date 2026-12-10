"""E-B6 lane model, OSM graph and stations, SUMO baseline, and the H3d decision (orx.lanes)."""

import numpy as np
import pandas as pd
import pytest
import shapely
from omegaconf import OmegaConf
from pyproj import Transformer

from orx import lanes
from orx.export import netconvert

GSD, PX = 0.08, 512
X0, Y1 = 0.0, PX * GSD
XC, YC = X0 + PX * GSD / 2, Y1 - PX * GSD / 2  # station at the centre of the tile

RD = "EPSG:28992"
_TO_RD = Transformer.from_crs("EPSG:4326", RD, always_xy=True)
_TO_LL = Transformer.from_crs(RD, "EPSG:4326", always_xy=True)
RD_X, RD_Y = _TO_RD.transform(4.49, 52.06)


def surface(lo, hi, gsd=GSD, px=PX, yc=YC):
    """Surface where the lateral offset from `yc` (north positive) lies in [lo, hi]."""
    ys = Y1 - (np.arange(px) + 0.5) * gsd
    rows = (ys - yc >= lo) & (ys - yc <= hi)
    return np.repeat(rows[:, None], px, axis=1)


def hline(offset, x_from=XC - 10, x_to=XC + 10):
    return np.array([[x_from, YC + offset], [x_to, YC + offset]])


def dashed(offset, x_from=XC - 10, x_to=XC + 10, dash=3.0):
    xs = np.arange(x_from, x_to, 2 * dash)
    return [np.array([[x, YC + offset], [min(x + dash, x_to), YC + offset]]) for x in xs]


def run_measure(surf, lines, dx=1.0, dy=0.0, x=XC, y=YC):
    return lanes.measure(lanes.Layers(surf, X0, Y1, GSD, lines), x, y, dx, dy)


def osm_elements(nodes, ways):
    """Overpass elements from nodes {id: (rd_x, rd_y)} and ways [(id, [node ids], tags)]."""
    els = []
    for nid, (x, y) in nodes.items():
        lon, lat = _TO_LL.transform(RD_X + x, RD_Y + y)
        els.append({"type": "node", "id": nid, "lat": lat, "lon": lon})
    for wid, nds, tags in ways:
        els.append({"type": "way", "id": wid, "nodes": nds, "tags": tags})
    return els


# ---------------------------------------------------------------- lane model


def test_measure_two_lanes_with_dashed_centre_line():
    lines = [hline(-3.3), hline(3.3), *dashed(0.0)]
    r = run_measure(surface(-3.5, 3.5), lines)
    assert r["n"] == 2 and r["found"] and r["inside"]
    assert r["w"] == pytest.approx(3.3, abs=0.1)
    assert r["c"] == pytest.approx(7.0, abs=0.1)


def test_measure_without_surface():
    r = run_measure(np.zeros((PX, PX), bool), [hline(0.0)])
    assert r["n"] == 0 and np.isnan(r["w"]) and r["c"] == 0 and not r["found"]


def test_measure_ignores_surface_runs_far_from_the_station():
    far = run_measure(surface(6.0, 9.0), [])
    assert not far["found"] and far["n"] == 0
    near = run_measure(surface(3.0, 6.0), [])  # nearest run within 5 m is used
    assert near["found"] and near["c"] == pytest.approx(3.0, abs=0.1) and near["n"] == 1


def test_measure_closes_gaps_below_half_a_metre():
    closed = surface(-3.5, 3.5)
    closed[(np.abs(Y1 - (np.arange(PX) + 0.5) * GSD - YC) < 0.2)] = False  # 0.4 m gap
    r = run_measure(closed, [])
    assert r["c"] == pytest.approx(7.0, abs=0.1)
    open_ = surface(-3.5, 3.5)
    open_[(np.abs(Y1 - (np.arange(PX) + 0.5) * GSD - YC) < 0.3)] = False  # 0.6 m gap
    r = run_measure(open_, [])
    assert r["c"] < 4.0


def test_measure_carriageway_cut_by_the_raster_border_is_not_inside():
    y = Y1 - 1.0  # 1 m below the northern border of the raster
    surf = surface(-3.5, 3.5, yc=y)
    r = run_measure(surf, [], y=y)
    assert r["found"] and not r["inside"]


def test_measure_ignores_lines_at_45_degrees():
    diag = [np.array([[XC - 5, YC + o - 5], [XC + 5, YC + o + 5]]) for o in (-3.3, 0.0, 3.3)]
    r = run_measure(surface(-3.5, 3.5), diag)
    assert r["n"] == 1 and r["w"] == pytest.approx(7.0, abs=0.1)


def test_measure_gaps_narrower_than_a_lane_hold_no_lane():
    r = run_measure(surface(-3.5, 3.5), [hline(-1.0), hline(1.0)])  # gaps 2.5, 2.0, 2.5
    assert r["n"] == 2 and r["w"] == pytest.approx(2.5, abs=0.1)


def test_measure_is_symmetric_in_the_station_direction():
    surf, lines = surface(-2.0, 5.0), [hline(1.5)]
    a = run_measure(surf, lines)
    b = run_measure(surf, lines, dx=-1.0)
    assert a["n"] == b["n"] == 2
    assert a["w"] == pytest.approx(3.5, abs=0.1)
    assert b["w"] == pytest.approx(a["w"], abs=0.05) and b["c"] == pytest.approx(a["c"], abs=0.05)


def test_skeleton_lines_of_a_bar_lie_on_its_centre_line():
    mask = np.zeros((40, 100), bool)
    mask[18:23, 10:91] = True
    out = lanes.skeleton_lines(mask, 100.0, 50.0, 0.1)
    assert out
    xy = np.concatenate(out)
    centre = 50.0 - (20 + 0.5) * 0.1
    assert np.abs(xy[:, 1] - centre).max() <= 0.1 + 1e-9  # the ends may bend by one pixel
    mid = (xy[:, 0] > 100.0 + 2.0) & (xy[:, 0] < 100.0 + 8.0)
    assert mid.any() and np.allclose(xy[mid, 1], centre)
    assert xy[:, 0].min() >= 100.0 + (10 + 0.5) * 0.1 - 1e-9
    assert xy[:, 0].max() <= 100.0 + (90 + 0.5) * 0.1 + 1e-9
    assert xy[:, 0].max() - xy[:, 0].min() > 7.0
    assert lanes.skeleton_lines(np.zeros((5, 5), bool), 0, 0, 1) == []


def test_skeleton_lines_drop_isolated_pixels():
    dots = np.zeros((20, 20), bool)
    dots[3, 3] = dots[10, 15] = True
    assert lanes.skeleton_lines(dots, 0, 0, 1) == []  # skan fails on isolated pixels alone
    dots[15, 2:12] = True
    (path,) = lanes.skeleton_lines(dots, 0, 0, 1)
    assert np.allclose(path[:, 1], -15.5)


# ---------------------------------------------------------------- OSM graph and stations

NODES = {
    1: (0, 0),
    2: (50, 0),
    3: (98, 0),
    4: (50, 62),
    5: (150, 0),
    6: (0, 20),
    7: (100, 20),
    8: (0, 60),
}
WAYS = [
    (10, [1, 2, 3], {"highway": "primary"}),
    (11, [2, 4], {"highway": "residential"}),
    (12, [6, 7], {"highway": "footway"}),
    (13, [3, 5], {"highway": "tertiary"}),
    (14, [1, 8], {"highway": "track"}),
]


def test_osm_graph_keeps_drivable_classes_and_finds_junctions():
    g = lanes.osm_graph(osm_elements(NODES, WAYS), RD)
    assert sorted(g.ways.way) == [10, 11, 13]
    assert g.junctions == {2}
    assert g.ways.set_index("way").loc[10, "geometry"].length == pytest.approx(98.0, abs=0.05)
    assert g.junction_xy.shape == (1, 2)
    assert g.junction_xy[0] == pytest.approx([RD_X + 50, RD_Y], abs=0.05)


def _boxes(x0, y0, x1, y1):
    return pd.Series([shapely.box(RD_X + x0, RD_Y + y0, RD_X + x1, RD_Y + y1)], index=["t"])


def test_stations_spacing_box_and_junction_distance():
    g = lanes.osm_graph(osm_elements(NODES, WAYS), RD)
    st = lanes.stations(g, _boxes(-5, -50, 70, 100))
    assert set(st.way) == {10, 11}  # way 13 lies outside the box
    assert set(st.tile) == {"t"}
    a = st[st.way == 10].s.to_numpy()
    assert a.max() == 65.0 and a.min() == 0.0
    assert not {45.0, 50.0, 55.0} & set(a)
    assert np.allclose(np.diff(a[a <= 40]), 5.0)
    jx = np.array([RD_X + 50, RD_Y])
    d = np.hypot(st.x - jx[0], st.y - jx[1])
    assert (d >= 10 - 1e-3).all()
    b = st[st.way == 11].s
    assert b.min() in (10.0, 15.0) and b.max() == 60.0
    assert st.station.is_unique and st.station.iloc[0].startswith("10_")


def test_stations_have_unit_directions_along_the_way_at_both_ends():
    g = lanes.osm_graph(osm_elements(NODES, WAYS), RD)
    p = {**lanes.PARAMS, "junction_m": 0.0}
    st = lanes.stations(g, _boxes(-5, -50, 200, 100), p)
    assert np.allclose(np.hypot(st.dx, st.dy), 1.0)
    a = st[st.way == 10].sort_values("s")
    for r in (a.iloc[0], a.iloc[-1]):  # s = 0 and the last station (s = 95)
        assert (r.dx, r.dy) == pytest.approx((1.0, 0.0), abs=1e-3)
    assert a.iloc[-1].s == 95.0
    b = st[st.way == 11].sort_values("s")
    assert (b.iloc[0].dx, b.iloc[0].dy) == pytest.approx((0.0, 1.0), abs=1e-3)
    assert (b.iloc[-1].dx, b.iloc[-1].dy) == pytest.approx((0.0, 1.0), abs=1e-3)


def test_stations_of_an_empty_graph():
    g = lanes.osm_graph([], RD)
    assert lanes.stations(g, _boxes(0, 0, 1, 1)).empty


# ---------------------------------------------------------------- helpers


def test_is_oneway():
    assert lanes.is_oneway({"oneway": "yes"})
    assert lanes.is_oneway({"oneway": "-1"})
    assert lanes.is_oneway({"junction": "roundabout"})
    assert lanes.is_oneway({"highway": "motorway"})
    assert lanes.is_oneway({"highway": "motorway_link"})
    assert not lanes.is_oneway({"highway": "motorway", "oneway": "no"})
    assert not lanes.is_oneway({"highway": "residential"})


def test_is_drivable():
    assert lanes.is_drivable({"highway": "residential"})
    assert lanes.is_drivable({"highway": "primary_link"})
    assert not lanes.is_drivable({"highway": "footway"})
    assert not lanes.is_drivable({"highway": "track"})
    assert not lanes.is_drivable({"highway": "pedestrian_link"})
    assert not lanes.is_drivable({})


def test_way_id():
    assert lanes.way_id("-123#4") == 123
    assert lanes.way_id("123#0") == 123
    assert lanes.way_id("123") == 123
    assert lanes.way_id(":J1_0") is None


def test_square_bounds():
    boxes = [shapely.box(0, 0, 10, 4), shapely.box(20, 10, 30, 20)]
    assert lanes.square_bounds(boxes, 5) == (-5, -10, 35, 30)


def test_match_is_greedy_one_to_one_within_the_maximum_distance():
    ref = np.array([[0.0, 0.0], [10.0, 0.0]])
    pred = np.array([[0.5, 0.0], [1.0, 0.0], [12.0, 0.0], [30.0, 0.0]])
    assert np.allclose(sorted(lanes.match(ref, pred)), [0.5, 2.0])
    assert np.allclose(lanes.match(np.array([[0.0, 0.0], [2.0, 0.0]]), np.array([[1.0, 0.0]])), [1])
    assert len(lanes.match(ref, pred, max_m=0.1)) == 0
    assert len(lanes.match(np.zeros((0, 2)), pred)) == 0
    assert len(lanes.match(ref, [])) == 0


# ---------------------------------------------------------------- SUMO round trip


def test_netconvert_round_trip_gives_lanes_per_way(tmp_path):
    nodes = {
        1: (-100, 0), 2: (0, 0), 3: (100, 0), 4: (0, -100), 5: (0, 100),
        6: (-100, 30), 7: (100, 30),
    }  # fmt: skip
    ways = [
        (100, [1, 2, 3], {"highway": "residential"}),
        (200, [4, 2, 5], {"highway": "primary", "lanes": "4"}),
        (300, [6, 7], {"highway": "footway"}),
    ]
    els = osm_elements(nodes, ways)
    osm, net = tmp_path / "x.osm", tmp_path / "x.net.xml"
    lanes.write_osm_xml(els, osm)
    netconvert("--osm-files", osm, "-o", net)
    edges = lanes.sumo_edges(net, RD)
    assert 300 not in edges  # the footway has no passenger lanes
    assert {100, 200} <= set(edges)
    xy = lambda x, y: (RD_X + x, RD_Y + y)  # noqa: E731
    st = pd.DataFrame(
        [
            {"station": "100_0", "way": 100, "x": xy(-50, 0)[0], "y": xy(-50, 0)[1]},
            {"station": "200_0", "way": 200, "x": xy(0, -50)[0], "y": xy(0, -50)[1]},
        ]
    )
    out = lanes.measure_osm(edges, st).set_index("station")
    assert out.loc["100_0", "n"] == 2
    assert out.loc["100_0", "w"] == pytest.approx(3.2)
    assert out.loc["200_0", "n"] == 4
    assert out.found.all() and out.inside.all()


# ---------------------------------------------------------------- H3d tests and decision


def matrix():
    return OmegaConf.create(
        {
            "report": {
                "kind": "lanes", "confirmatory": "nl", "min_tiles": 8, "alpha": 0.05,
                "n_resamples": 200, "seed": 0,
            }
        }
    )  # fmt: skip


def tile_table(n, sign=1.0, country_offset=0.0):
    """Tile means whose OSM error exceeds the layer error by `sign` times a growing amount."""
    idx = pd.Index([f"t{i}" for i in range(n)], name="tile")
    d = (np.arange(n) + 1) * 0.1 + country_offset
    cols = {}
    for k in ("count_err", "width_err"):
        cols[f"layers_{k}"] = np.full(n, 0.5)
        cols[f"osm_{k}"] = 0.5 + sign * d
    return pd.DataFrame(cols, index=idx)


def test_station_metrics():
    ref = pd.DataFrame({"station": ["a", "b", "c"], "n": [2, 2, 1], "w": [3.0, 3.0, 4.0],
                        "c": [6.0, 6.0, 4.0]})  # fmt: skip
    src = pd.DataFrame({"station": ["b", "a", "d"], "n": [3, 2, 9], "w": [2.0, 3.5, 1.0],
                        "c": [6.5, 6.0, 1.0]})  # fmt: skip
    m = lanes.station_metrics(ref, src).set_index("station")
    assert list(m.index) == ["a", "b"]
    assert m.loc["a"].tolist() == pytest.approx([0.0, 1.0, 0.5, 0.0])
    assert m.loc["b"].tolist() == pytest.approx([1.0, 0.0, 1.0, 0.5])


def test_tests_and_decide_support_h3d_with_ten_tiles():
    t = lanes.tests(matrix(), {"nl": tile_table(10), "ch": tile_table(10)})
    kinds = t.groupby("kind").size().to_dict()
    assert kinds["test"] == 2
    fam = t[t.kind == "test"]
    assert set(fam.metric) == {"count_err", "width_err"} and set(fam.country) == {"nl"}
    assert fam.p_holm.notna().all() and (fam.p_holm < 0.05).all() and fam.holds.all()
    assert t[t.kind == "exploratory"].p_holm.isna().all()
    assert (fam.hypothesis == "H3d").all()
    d = lanes.decide(t).iloc[0]
    assert d.status == "supported" and d.tests == 2 and d.holding == 2


def test_tests_and_decide_untested_with_five_tiles():
    t = lanes.tests(matrix(), {"nl": tile_table(5)})
    assert t.p.isna().all() and t.p_holm.isna().all()
    d = lanes.decide(t).iloc[0]
    assert d.status == "untested" and d.tests == 0


def test_decide_contradicted_when_the_layers_are_worse():
    t = lanes.tests(matrix(), {"nl": tile_table(10, sign=-1.0)})
    fam = t[t.kind == "test"]
    assert fam.against.all() and not fam.holds.any()
    assert lanes.decide(t).iloc[0].status == "contradicted"
