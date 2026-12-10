"""E-B6 export: segments, segment lanes, plain XML, and the stages of orx ablate (orx.export)."""

import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import pytest
import shapely
from omegaconf import OmegaConf
from pyproj import Transformer

from orx import ablate, export, lanes

RD = "EPSG:28992"
_TO_RD = Transformer.from_crs("EPSG:4326", RD, always_xy=True)
_TO_LL = Transformer.from_crs(RD, "EPSG:4326", always_xy=True)
RD_X, RD_Y = _TO_RD.transform(4.49, 52.06)


def graph(nodes, ways):
    els = []
    for nid, (x, y) in nodes.items():
        lon, lat = _TO_LL.transform(RD_X + x, RD_Y + y)
        els.append({"type": "node", "id": nid, "lat": lat, "lon": lon})
    for wid, nds, tags in ways:
        els.append({"type": "way", "id": wid, "nodes": nds, "tags": tags})
    return lanes.osm_graph(els, RD)


def box(x0, y0, x1, y1):
    return shapely.box(RD_X + x0, RD_Y + y0, RD_X + x1, RD_Y + y1)


# ---------------------------------------------------------------- segments


def test_segments_split_at_junctions_and_cut_at_the_square():
    nodes = {1: (0, 0), 2: (50, 0), 3: (100, 0), 4: (50, 60)}
    ways = [
        (10, [1, 2, 3], {"highway": "primary"}),
        (11, [2, 4], {"highway": "residential"}),
    ]
    seg = export.segments(graph(nodes, ways), box(20, -50, 80, 100))
    assert len(seg) == 3
    ends = sorted(zip(seg.from_node, seg.to_node, strict=True))
    assert ends == [("2", "4"), ("2", "b1"), ("b0", "2")]
    assert (seg.from_node != seg.to_node).all()
    assert set(seg[seg.osm_way == 10].way) == {"10_0", "10_1"}
    # the node shared by three segments keeps its OSM id
    assert (seg.from_node.eq("2") | seg.to_node.eq("2")).sum() == 3
    lengths = dict(
        zip(seg.from_node + seg.to_node, shapely.length(seg.geometry.to_numpy()), strict=True)
    )
    assert lengths["b02"] == pytest.approx(30.0, abs=0.05)
    assert lengths["2b1"] == pytest.approx(30.0, abs=0.05)
    assert lengths["24"] == pytest.approx(60.0, abs=0.05)


def test_segments_drop_pieces_shorter_than_a_metre():
    nodes = {1: (0, 0), 2: (50, 0)}
    seg = export.segments(
        graph(nodes, [(10, [1, 2], {"highway": "residential"})]), box(-50, -50, 0.5, 50)
    )
    assert seg.empty


def test_segments_split_a_closed_way_at_a_midpoint_node():
    nodes = {1: (0, 0), 2: (30, 0), 3: (30, 30), 4: (0, 30), 5: (-40, 0)}
    ways = [
        (10, [1, 2, 3, 4, 1], {"highway": "residential"}),
        (11, [1, 5], {"highway": "residential"}),
    ]
    seg = export.segments(graph(nodes, ways), box(-100, -100, 100, 100))
    ring = seg[seg.osm_way == 10]
    assert len(ring) == 2
    assert (seg.from_node != seg.to_node).all()
    mids = set(ring.from_node) | set(ring.to_node)
    assert "1" in mids and any(n.startswith("m") for n in mids)
    assert shapely.length(ring.geometry.to_numpy()).sum() == pytest.approx(120.0, abs=0.1)
    assert len(seg[seg.osm_way == 11]) == 1


# ---------------------------------------------------------------- segment lanes


def meas(n, w=3.0, c=None):
    n = list(n)
    return pd.DataFrame(
        {
            "station": [f"s{i}" for i in range(len(n))],
            "n": n,
            "w": [w] * len(n),
            "c": [w * max(k, 1) if c is None else c for k in n],
        }
    )


def two_way():
    return pd.Series({"oneway": False})


def test_segment_lanes_without_measured_station():
    for m in (meas([]), meas([0, 0])):
        out = export.segment_lanes(two_way(), m)
        assert (out["lanes_fwd"], out["lanes_bwd"]) == (1, 1)
        assert np.isnan(out["width_m"]) and out["n_measured"] == 0
    out = export.segment_lanes(pd.Series({"oneway": True}), meas([]))
    assert (out["lanes_fwd"], out["lanes_bwd"]) == (1, 0) and np.isnan(out["width_m"])


def test_segment_lanes_odd_count_gives_the_extra_lane_to_the_way_direction():
    out = export.segment_lanes(two_way(), meas([3, 3, 3]))
    assert (out["lanes_fwd"], out["lanes_bwd"]) == (2, 1)
    assert out["width_m"] == pytest.approx(3.0)
    out = export.segment_lanes(pd.Series({"oneway": True}), meas([2, 2]))
    assert (out["lanes_fwd"], out["lanes_bwd"]) == (2, 0)


def test_segment_lanes_single_lane_keeps_one_per_direction_with_half_carriageway():
    out = export.segment_lanes(two_way(), meas([1, 1, 1], w=3.5, c=3.5))
    assert (out["lanes_fwd"], out["lanes_bwd"]) == (1, 1)
    assert out["width_m"] == pytest.approx(1.75)
    assert out["carriageway_m"] == pytest.approx(3.5)


def test_segment_lanes_median_rounds_half_up():
    assert export.segment_lanes(two_way(), meas([2, 3]))["median_lanes"] == 3
    assert export.segment_lanes(two_way(), meas([1, 2]))["median_lanes"] == 2
    assert export.segment_lanes(two_way(), meas([2, 2, 3]))["median_lanes"] == 2
    # stations without lanes do not enter the median
    out = export.segment_lanes(two_way(), meas([0, 0, 2]))
    assert out["median_lanes"] == 2 and out["n_stations"] == 3 and out["n_measured"] == 1


# ---------------------------------------------------------------- plain XML


def segs_frame():
    def line(*pts):
        return shapely.LineString([(RD_X + x, RD_Y + y) for x, y in pts])

    rows = [("a", "1", "2", line((-100, 0), (0, 0)), 1, 1, np.nan, False)]
    cols = ["way", "from_node", "to_node", "geometry", "lanes_fwd", "lanes_bwd"]
    cols += ["width_m", "reverse"]
    return pd.DataFrame(rows, columns=cols)


def t_junction():
    def line(*pts):
        return shapely.LineString([(RD_X + x, RD_Y + y) for x, y in pts])

    rows = [
        ("a", "1", "2", line((-100, 0), (0, 0)), 1, 1, np.nan, False),
        ("b", "2", "3", line((0, 0), (100, 0)), 2, 1, 3.0, False),
        ("c", "2", "4", line((0, 0), (0, 100)), 2, 0, 3.5, False),
    ]
    cols = ["way", "from_node", "to_node", "geometry", "lanes_fwd", "lanes_bwd"]
    return pd.DataFrame(rows, columns=[*cols, "width_m", "reverse"])


def test_plain_xml_round_trip_through_opendrive_keeps_lane_counts(tmp_path):
    nod, edg = tmp_path / "n.xml", tmp_path / "e.xml"
    net, xodr, re_net = tmp_path / "x.net.xml", tmp_path / "x.xodr", tmp_path / "re.net.xml"
    export.plain_xml(t_junction(), RD, nod, edg)
    export.netconvert("--node-files", nod, "--edge-files", edg, "--proj.plain-geo", "--proj.utm",
                      "--output.original-names", "-o", net, "--opendrive-output", xodr)  # fmt: skip
    export.netconvert("--opendrive-files", xodr, "-o", re_net)
    exported = export.edge_lanes(net)
    assert exported == {"a": 1, "-a": 1, "b": 2, "-b": 1, "c": 2}
    roads = export.sumo_ids(xodr)
    assert sorted(roads.values()) == sorted(exported)
    kept = export.check_lanes(exported, roads, export.edge_lanes(re_net))
    assert kept.kept.all() and (kept.reimported_edges == 1).all()


def test_check_lanes_flags_lost_lanes_and_missing_roads():
    exported = {"a": 2, "b": 1, "c": 1}
    roads = {"7": "a", "8": "b"}
    reimported = {"-7": 2, "-7.1": 2, "-8": 2}
    kept = export.check_lanes(exported, roads, reimported).set_index("edge")
    assert kept.loc["a"].kept and kept.loc["a"].reimported_edges == 2  # two lane sections
    assert not kept.loc["b"].kept  # a lane more after the reimport
    assert not kept.loc["c"].kept and kept.loc["c"].reimported_edges == 0  # no road


def test_plain_xml_reverse_oneway_runs_against_the_way(tmp_path):
    segs = segs_frame().iloc[:1].copy()
    segs["lanes_bwd"], segs["reverse"] = 0, True
    nod, edg = tmp_path / "n.xml", tmp_path / "e.xml"
    export.plain_xml(segs, RD, nod, edg)
    (edge,) = ET.parse(edg).getroot().findall("edge")
    assert (edge.get("from"), edge.get("to"), edge.get("numLanes")) == ("2", "1", "1")


# ---------------------------------------------------------------- stages of orx ablate


def test_ablate_stages_hold_lanes_and_export():
    assert "lanes" in ablate.STAGES and "export" in ablate.STAGES


def boom(*a, **k):
    raise AssertionError("must not run")


def test_ablate_skips_lanes_and_export_without_sections(monkeypatch):
    m = OmegaConf.create({"name": "x", "experiments": [], "seeds": []})
    monkeypatch.setattr(ablate, "load_matrix", lambda name: m)
    monkeypatch.setattr(ablate, "runs", lambda m: [])
    monkeypatch.setattr(lanes, "run_matrix", boom)
    monkeypatch.setattr(export, "run", boom)
    assert ablate.run("x") == []


def test_ablate_runs_lanes_and_export_with_sections(monkeypatch):
    m = OmegaConf.create({"name": "x", "lanes": {"a": 1}, "export": {"b": 1}})
    calls = []
    monkeypatch.setattr(ablate, "load_matrix", lambda name: m)
    monkeypatch.setattr(ablate, "runs", lambda m: [])
    monkeypatch.setattr(lanes, "run_matrix", lambda m, **k: calls.append("lanes") or ["lanes nl"])
    monkeypatch.setattr(export, "run", lambda m, **k: calls.append("export"))
    assert ablate.run("x") == ["lanes nl"]
    assert calls == ["lanes", "export"]
    calls.clear()
    assert ablate.run("x", stages=("export",)) == [] and calls == ["export"]


def test_netconvert_leaves_the_proj_settings_of_the_process(monkeypatch):
    """Importing `sumo` sets PROJ_LIB and PROJ_DATA for the process, and rasterio then fails on
    the PROJ database of the wheel. netconvert must not import it."""
    import os
    import sys

    monkeypatch.delenv("PROJ_LIB", raising=False)
    monkeypatch.delenv("PROJ_DATA", raising=False)
    monkeypatch.delitem(sys.modules, "sumo", raising=False)
    r = export.netconvert("--version", check=False)
    assert "netconvert" in (r.stdout + r.stderr).lower()
    assert "PROJ_LIB" not in os.environ and "PROJ_DATA" not in os.environ
    assert "sumo" not in sys.modules
