import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import shapely

from orx.config import load_data_config
from orx.data import osm
from orx.data.osm import (
    parse_lanes,
    parse_width,
    query_area,
    road_classes,
    road_width,
    snapshot_date,
    snapshot_path,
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
