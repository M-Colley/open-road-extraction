import json

import geopandas as gpd
import numpy as np
import pytest
import rasterio
import shapely
from rasterio.transform import from_origin
from test_tiles import CRS, write_raw

from orx.data.labels import IGNORE, burn, process_chip
from orx.data.tiles import Grid, chip_grid

GRID = Grid(from_origin(0.0, 100.0, 0.6, 0.6), 200, 167)


@pytest.fixture(autouse=True)
def _env(tmp_path, monkeypatch):
    monkeypatch.setenv("ORX_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("ORX_ROOT", str(tmp_path / "repo"))


def hline(y, x0=10.0, x1=100.0):
    return shapely.LineString([(x0, y), (x1, y)])


def test_burn_fixed_width():
    out = burn([hline(50.0)], 1.5, GRID)
    assert (out[:, 100] == 1).sum() == 5
    assert set(np.unique(out)) == {0, 1}


def test_burn_ignore_band():
    out = burn([hline(50.0)], 1.5, GRID, ignore_factor=2.0)
    col = out[:, 100]
    ones = np.flatnonzero(col == 1)
    assert len(ones) == 5
    assert col[ones[0] - 1] == IGNORE and col[ones[-1] + 1] == IGNORE
    assert (col == IGNORE).sum() == 5  # 10 px outer band minus 5 px road
    assert set(np.unique(out)) == {0, 1, IGNORE}


def test_burn_road_precedence_over_ignore():
    # the ignore band of the first line (46 to 54 m) overlaps the road band of the second
    out = burn([hline(50.0), hline(53.0)], 1.5, GRID, ignore_factor=2.0)
    solo = burn([hline(53.0)], 1.5, GRID, ignore_factor=2.0)
    assert (out[solo == 1] == 1).all()
    assert (out[:, 100] == 1).sum() > 5


def test_burn_empty():
    out = burn(np.empty(0, dtype=object), 1.5, GRID, ignore_factor=2.0)
    assert out.shape == (167, 200) and out.dtype == np.uint8 and not out.any()
    assert not burn([], [], GRID).any()


def test_burn_per_line_widths():
    out = burn([hline(30.0), hline(70.0)], np.array([1.5, 3.0]), GRID)
    assert (out[:, 100] == 1).sum() == 5 + 10


def test_process_chip(tmp_path):
    src = tmp_path / "raw.tif"
    write_raw(src)
    with rasterio.open(src) as f:
        bounds = tuple(f.bounds)
    grid = chip_grid(bounds, CRS, 0.6)
    lon, lat = (bounds[0] + bounds[2]) / 2, (bounds[1] + bounds[3]) / 2
    human = tmp_path / "human.geojson"
    dx = 0.0004
    line = shapely.LineString([(lon - dx, lat), (lon + dx, lat)])
    gpd.GeoSeries([line], crs="EPSG:4326").to_file(human, driver="GeoJSON")
    centre = gpd.GeoSeries([shapely.Point(lon, lat)], crs="EPSG:4326").to_crs(CRS).iloc[0]
    osm_line = shapely.LineString([(centre.x - 20, centre.y + 3), (centre.x + 20, centre.y + 3)])
    task = {
        "id": "AOI_2_Test_img1",
        "src": src,
        "image": tmp_path / "root" / "images" / "AOI_2_Test_img1.tif",
        "labels": tmp_path / "root" / "labels",
        "crs": CRS,
        "grid": grid,
        "pct": (2, 98),
        "half_width": 1.5,
        "human": human,
        "sets": {"osm_now_fixed": (np.array([osm_line], dtype=object), 1.5, 0.0)},
    }
    res = process_chip(task)
    assert {"id", "width", "height", "valid_frac", "footprint", "p_lo_b0", "p_hi_b2"} <= set(res)
    assert {"road_frac_human_fixed", "road_frac_osm_now_fixed"} <= set(res)
    assert res["id"] == "AOI_2_Test_img1"
    assert (res["width"], res["height"]) == (grid.width, grid.height)
    assert 0 < res["valid_frac"] < 1
    assert 0 < res["road_frac_human_fixed"] < 0.3
    assert 0 < res["road_frac_osm_now_fixed"] < 0.3
    fp = shapely.from_wkb(res["footprint"])
    assert fp.geom_type in {"Polygon", "MultiPolygon"} and fp.area > 0
    json.dumps({k: v for k, v in res.items() if k != "footprint"})

    with rasterio.open(task["image"]) as f:
        img = f.read()
    nodata = (img == 0).all(axis=0)
    assert nodata.any()
    for name in ("human_fixed", "osm_now_fixed"):
        with rasterio.open(task["labels"] / name / "AOI_2_Test_img1.tif") as f:
            mask = f.read(1)
            assert f.dtypes == ("uint8",)
        assert (mask[nodata] == IGNORE).all()
        assert (mask == 1).any()
        assert set(np.unique(mask)) <= {0, 1, IGNORE}
