import hashlib
import re

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import requests
import shapely
from omegaconf import OmegaConf

from orx.config import load_data_config
from orx.data import osm
from orx.data.osm import (
    TAG_COLUMNS,
    OverpassLimitError,
    fetch,
    fetch_cell,
    grid_cells,
    overpass_ql,
    parse_lanes,
    parse_width,
    query_area,
    road_classes,
    road_width,
    run_query,
    snapshot_date,
    snapshot_path,
    ways_frame,
)


@pytest.fixture(scope="module")
def cfg():
    return load_data_config("spacenet")


@pytest.fixture(autouse=True)
def _env(tmp_path, monkeypatch, cfg):
    monkeypatch.setenv("ORX_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("ORX_ROOT", str(tmp_path / "repo"))


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("5", 5.0), ("5.5 m", 5.5), ("3,5", 3.5), ("12'", 3.6576), ("12 ft", 3.6576)],
)
def test_parse_width(raw, expected):
    assert parse_width(raw) == pytest.approx(expected)


@pytest.mark.parametrize("raw", ["", None, pd.NA, np.nan, "wide"])
def test_parse_width_missing(raw):
    assert np.isnan(parse_width(raw))


@pytest.mark.parametrize(("raw", "expected"), [("2", 2.0), ("2;3", 3.0), ("12", 12.0)])
def test_parse_lanes(raw, expected):
    assert parse_lanes(raw) == expected


@pytest.mark.parametrize("raw", ["0", "abc", pd.NA, None, "13"])
def test_parse_lanes_invalid(raw):
    assert np.isnan(parse_lanes(raw))


def frame(rows):
    return pd.DataFrame(rows, columns=["highway", "lanes", "width"]).astype("string")


def test_road_width_precedence(cfg):
    df = frame(
        [
            ("residential", "4", "5"),  # width wins over lanes
            ("residential", "2", None),  # 2 x 3.0
            ("motorway", "2", None),  # 2 x 3.5
            ("trunk_link", "2", None),  # links use the major lane width
            ("residential", None, None),  # default 2 lanes
            ("living_street", None, None),  # default 1 lane
            ("motorway_link", None, None),  # link: 1 x 3.5
            ("primary_link", None, None),  # link: 1 x 3.0
            ("residential", "0", None),  # invalid lanes fall back to defaults
            ("residential", None, "100"),  # width above max is dropped
            ("residential", None, "1"),  # width below min is dropped
            ("motorway", "12", None),  # 42 m clipped to max
        ]
    )
    got = road_width(df, cfg.labels)
    assert got.tolist() == pytest.approx([5, 6, 7, 7, 6, 3, 3.5, 3, 6, 6, 6, 40])


def test_road_width_bounds_are_inclusive(cfg):
    df = frame(
        [("residential", None, "40"), ("residential", None, "2"), ("residential", None, None)]
    )
    assert road_width(df, cfg.labels).tolist() == [40.0, 2.0, 6.0]


def test_road_width_all_widths_present(cfg):
    df = frame([("residential", None, "40"), ("residential", None, "100")])
    assert road_width(df, cfg.labels).tolist() == [40.0, 6.0]


def test_query_area_contains_footprints(cfg):
    fps = [
        shapely.box(-115.10, 36.10, -115.09, 36.11),
        shapely.box(-115.05, 36.12, -115.03, 36.13),
    ]
    area = query_area(fps, cfg.tile_filter.zoom, cfg.osm.pad_deg)
    assert all(area.contains(g) for g in fps)


def test_snapshot_date(cfg):
    assert snapshot_date("vegas", "date", cfg) == "2015-10-22"
    assert snapshot_date("vegas", "now", cfg) == str(cfg.osm.current_date)
    with pytest.raises(ValueError, match="unknown snapshot"):
        snapshot_date("vegas", "later", cfg)


def test_road_classes(cfg):
    cfg = cfg.copy()
    cfg.osm.track = False
    assert "track" not in road_classes(cfg)
    cfg.osm.track = True
    assert road_classes(cfg)[-1] == "track"
    assert len(road_classes(cfg)) == len(cfg.osm.roads) + 1


def test_load_roads(cfg):
    cfg = cfg.copy()
    cfg.osm.track = False
    line = shapely.LineString([(0, 0), (0.001, 0)])
    gdf = gpd.GeoDataFrame(
        {
            "osmid": [1, 2, 3, 4],
            "highway": ["residential", "footway", "track", "motorway_link"],
            "lanes": pd.array([None, None, None, "2"], dtype="string"),
            "width": pd.array(["8", None, None, None], dtype="string"),
            "geometry": [line] * 4,
        },
        crs="EPSG:4326",
    )
    path = snapshot_path("vegas", "now")
    path.parent.mkdir(parents=True)
    gdf.to_parquet(path)
    out = osm.load_roads("vegas", "now", cfg)
    assert out["osmid"].tolist() == [1, 4]
    assert out["width_m"].tolist() == pytest.approx([8.0, 7.0])
    cfg.osm.track = True
    assert osm.load_roads("vegas", "now", cfg)["osmid"].tolist() == [1, 3, 4]
    with pytest.raises(FileNotFoundError):
        osm.load_roads("paris", "now", cfg)


def flat(cells):
    return [v for c in sorted(cells) for v in c]


def test_grid_cells_count_and_bounds():
    area = shapely.box(0, 0, 0.1, 0.05)
    cells = grid_cells(area, 0.05)
    assert len(cells) == 2
    assert all(area.covers(shapely.box(*c)) for c in cells)
    assert flat(cells) == pytest.approx([0, 0, 0.05, 0.05, 0.05, 0, 0.1, 0.05])


def test_grid_cells_clipped_to_area():
    cells = grid_cells(shapely.box(0, 0, 0.08, 0.03), 0.05)
    assert flat(cells) == pytest.approx([0, 0, 0.05, 0.03, 0.05, 0, 0.08, 0.03])


def test_grid_cells_l_shape_clipped():
    area = shapely.union_all([shapely.box(0, 0, 0.1, 0.05), shapely.box(0, 0.05, 0.03, 0.1)])
    cells = grid_cells(area, 0.05)
    assert len(cells) == 3
    assert shapely.union_all([shapely.box(*c) for c in cells]).covers(area)
    # The upper cell touches the lower box along y = 0.05; that edge must not widen its bounds.
    assert sorted(cells)[1] == pytest.approx((0, 0.05, 0.03, 0.1))


def test_grid_cells_drop_edge_touching():
    area = shapely.union_all([shapely.box(0, 0, 0.05, 0.05), shapely.box(0.05, 0.05, 0.1, 0.1)])
    cells = grid_cells(area, 0.05)
    assert flat(cells) == pytest.approx([0, 0, 0.05, 0.05, 0.05, 0.05, 0.1, 0.1])


def test_overpass_ql_format():
    q = overpass_ql((-115.1, 36.1, -115.0, 36.2), "2015-10-22", ["a", "b"])
    assert '[date:"2015-10-22T00:00:00Z"]' in q
    assert "(36.100000,-115.100000,36.200000,-115.000000)" in q
    assert '"highway"~"^(a|b)$"' in q
    assert q.endswith("out tags geom;")


def test_overpass_ql_placeholder_order():
    assert overpass_ql(("W", "S", "E", "N"), "2020-01-01", ["a"]).count("(S,W,N,E)") == 1


class FakeResponse:
    def __init__(self, status=200, reason="OK", data=None, bad_json=False):
        self.status_code, self.reason, self.data, self.bad_json = status, reason, data, bad_json

    def json(self):
        if self.bad_json:
            raise ValueError("bad json")
        return self.data

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} {self.reason}")


class FakeSession:
    def __init__(self, script):
        self.script, self.calls = list(script), 0

    def post(self, url, data=None, timeout=None):
        self.calls += 1
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


@pytest.fixture
def session(monkeypatch):
    def make(script):
        sess = FakeSession(script)
        monkeypatch.setattr("orx.data.download.http_session", lambda *a, **k: sess)
        return sess

    return make


OK = {"elements": [{"type": "way", "id": 1}]}


def cache_file(cache, query, url="http://x/api"):
    key = f"{url.rstrip('/')}/interpreter\n{query}"
    return cache / f"{hashlib.sha256(key.encode()).hexdigest()[:32]}.json"


def test_run_query_writes_and_reads_cache(session, tmp_path):
    sess = session([FakeResponse(data=OK)])
    cache = tmp_path / "cache"
    assert run_query("q", "http://x/api/", cache, pause_s=0) == OK
    assert cache_file(cache, "q").is_file()
    assert run_query("q", "http://x/api", cache, pause_s=0) == OK
    assert sess.calls == 1


@pytest.mark.parametrize(
    "first",
    [
        FakeResponse(502, "Bad Gateway"),
        FakeResponse(429, "Too Many Requests"),
        requests.ConnectionError("down"),
        FakeResponse(bad_json=True),
    ],
)
def test_run_query_retries(session, tmp_path, first):
    sess = session([first, FakeResponse(data=OK)])
    assert run_query("q", "http://x", tmp_path, pause_s=0) == OK
    assert sess.calls == 2


@pytest.mark.parametrize("remark", ["runtime error: out of memory", "Query timed out in x"])
def test_run_query_limit_remarks(session, tmp_path, remark):
    session([FakeResponse(data={"elements": [], "remark": remark})])
    with pytest.raises(OverpassLimitError):
        run_query("q", "http://x", tmp_path / "c", pause_s=0)
    assert not (tmp_path / "c").exists()


def test_run_query_other_remark_exhausts_attempts(session, tmp_path):
    remark = {"remark": "runtime error: open64: Dispatcher_Client"}
    sess = session([FakeResponse(data=remark)] * 3)
    with pytest.raises(RuntimeError, match="failed 3 times") as e:
        run_query("q", "http://x", tmp_path / "c", attempts=3, pause_s=0)
    assert not isinstance(e.value, OverpassLimitError)
    assert sess.calls == 3
    assert not (tmp_path / "c").exists()


def test_run_query_http_error_is_immediate(session, tmp_path):
    sess = session([FakeResponse(400, "Bad Request"), FakeResponse(data=OK)])
    with pytest.raises(requests.HTTPError):
        run_query("q", "http://x", tmp_path, pause_s=0)
    assert sess.calls == 1


def make_osm(depth=3):
    return OmegaConf.create(
        {
            "query_values": ["a", "b"],
            "overpass_url": "http://x/api",
            "max_split_depth": depth,
            "cell_deg": 0.05,
        }
    )


BBOX = re.compile(r"\(([-\d.]+),([-\d.]+),([-\d.]+),([-\d.]+)\);out")


def query_bounds(query):
    s, w, n, e = map(float, BBOX.search(query).groups())
    return (w, s, e, n)


@pytest.fixture
def limited(monkeypatch):
    def make(max_width):
        def fake(query, url, cache, **kw):
            b = query_bounds(query)
            if b[2] - b[0] > max_width + 1e-9:
                raise OverpassLimitError("out of memory")
            return {"bounds": b}

        monkeypatch.setattr("orx.data.osm.run_query", fake)

    return make


def test_fetch_cell_no_split(limited, tmp_path):
    limited(1.0)
    out = fetch_cell((0, 0, 0.8, 0.8), "2020-01-01", make_osm(), tmp_path)
    assert len(out) == 1


def test_fetch_cell_splits_into_tiling_quadrants(limited, tmp_path):
    limited(0.5)
    out = fetch_cell((0, 0, 0.8, 0.8), "2020-01-01", make_osm(), tmp_path)
    boxes = [shapely.box(*r["bounds"]) for r in out]
    assert len(boxes) == 4
    assert shapely.union_all(boxes).equals(shapely.box(0, 0, 0.8, 0.8))
    assert sum(b.area for b in boxes) == pytest.approx(0.64)


def test_fetch_cell_nested_split(limited, tmp_path):
    limited(0.25)
    out = fetch_cell((0, 0, 0.8, 0.8), "2020-01-01", make_osm(), tmp_path)
    boxes = [shapely.box(*r["bounds"]) for r in out]
    assert len(boxes) == 16
    assert shapely.union_all(boxes).equals(shapely.box(0, 0, 0.8, 0.8))


def test_fetch_cell_raises_at_max_depth(limited, tmp_path):
    limited(0.25)
    with pytest.raises(OverpassLimitError):
        fetch_cell((0, 0, 0.8, 0.8), "2020-01-01", make_osm(depth=1), tmp_path)
    with pytest.raises(OverpassLimitError):
        fetch_cell((0, 0, 0.8, 0.8), "2020-01-01", make_osm(depth=0), tmp_path)


def way(i, pts, **tags):
    return {
        "type": "way",
        "id": i,
        "tags": tags,
        "geometry": [None if p is None else {"lon": p[0], "lat": p[1]} for p in pts],
    }


def test_ways_frame_filters_and_dedupes():
    line = [(0, 0), (1, 1)]
    r1 = {
        "elements": [
            way(5, line, highway="residential", lanes="2"),
            {"type": "node", "id": 9, "lat": 0, "lon": 0},
            {"type": "relation", "id": 8},
            way(7, [(0, 0), None, (2, 2)], highway="service"),
            way(6, [(0, 0)], highway="service"),
            way(10, [None, None], highway="service"),
        ]
    }
    r2 = {"elements": [way(5, line, highway="residential", lanes="2"), way(3, [(0, 0), (1, 0)])]}
    gdf = ways_frame([r1, r2])
    assert gdf["osmid"].tolist() == [3, 5, 7]
    assert gdf.crs.to_epsg() == 4326
    assert list(gdf.loc[2, "geometry"].coords) == [(0, 0), (2, 2)]
    for c in TAG_COLUMNS:
        assert isinstance(gdf[c].dtype, pd.StringDtype)
    assert pd.isna(gdf.loc[0, "highway"])
    assert gdf.loc[1, "lanes"] == "2"
    assert pd.isna(gdf.loc[2, "lanes"])


@pytest.mark.parametrize(
    "responses", [[], [{}], [{"elements": []}, {"elements": [{"type": "node"}]}]]
)
def test_ways_frame_empty(responses):
    gdf = ways_frame(responses)
    assert len(gdf) == 0
    assert list(gdf.columns) == ["osmid", *TAG_COLUMNS, "geometry"]
    assert gdf.crs.to_epsg() == 4326


def test_fetch_returns_frame_and_min_timestamp(monkeypatch, tmp_path):
    monkeypatch.setenv("ORX_DATA_DIR", str(tmp_path))
    stamps = iter(["2026-01-02T00:00:00Z", "2025-12-31T23:59:59Z", "2026-03-01T00:00:00Z"])
    ids = iter([2, 1, 2])

    def fake(query, url, cache, **kw):
        assert cache == tmp_path / "cache" / "overpass"
        return {
            "osm3s": {"timestamp_osm_base": next(stamps)},
            "elements": [way(next(ids), [(0, 0), (1, 1)], highway="residential")],
        }

    monkeypatch.setattr("orx.data.osm.run_query", fake)
    gdf, base = fetch(shapely.box(0, 0, 0.1, 0.05), "2020-01-01", make_osm())
    assert base == "2025-12-31T23:59:59Z"
    assert gdf["osmid"].tolist() == [1, 2]
