"""Unit tests of orx.data.labels: buffer geometry, ignore bands, label sets, and the chip loop."""

from concurrent.futures import ThreadPoolExecutor

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
import shapely
from omegaconf import OmegaConf
from rasterio.transform import from_origin
from test_tiles import CRS, PX_LAT, write_raw

from orx.config import load_data_config
from orx.data import labels as lb
from orx.data.labels import IGNORE, burn, human_lines
from orx.data.tiles import Grid

# 1 m pixels on a 32 x 32 grid. Row r covers y in [31 - r, 32 - r], column c covers x in [c, c + 1].
G1 = Grid(from_origin(0.0, 32.0, 1.0, 1.0), 32, 32)

pytestmark = pytest.mark.filterwarnings("ignore::rasterio.errors.NotGeoreferencedWarning")


@pytest.fixture(autouse=True)
def _env(tmp_path, monkeypatch):
    monkeypatch.setenv("ORX_DATA_DIR", str(tmp_path / "data"))


def hline(y, x0=4.0, x1=28.0):
    return shapely.LineString([(x0, y), (x1, y)])


def vline(x, y0=4.0, y1=28.0):
    return shapely.LineString([(x, y0), (x, y1)])


def test_burn_width_in_pixels_follows_half_width():
    # The line is on row 15 (y 16.5). A pixel is road when its centre is within the half width.
    for half, rows in ((0.6, [15]), (1.2, [14, 15, 16]), (2.2, [13, 14, 15, 16, 17])):
        out = burn([hline(16.5)], half, G1)
        assert np.flatnonzero(out[:, 16] == 1).tolist() == rows
        assert set(np.unique(out)) == {0, 1}


def test_burn_ignore_band_hand_values():
    # half 1.2 m: road rows 14 to 16. ignore factor 2 reaches 2.4 m: ignore rows 13 and 17.
    out = burn([hline(16.5)], 1.2, G1, ignore_factor=2.0)
    col = out[:, 16]
    assert np.flatnonzero(col == 1).tolist() == [14, 15, 16]
    assert np.flatnonzero(col == IGNORE).tolist() == [13, 17]
    assert (col[:13] == 0).all() and (col[18:] == 0).all()


def test_burn_vertical_line_profile():
    v = burn([vline(15.5)], 1.2, G1, ignore_factor=2.0)
    # x = 15.5 is column 15; y = 16.5 is row 15. Same profile across columns.
    assert np.flatnonzero(v[16, :] == 1).tolist() == [14, 15, 16]
    assert np.flatnonzero(v[16, :] == IGNORE).tolist() == [13, 17]


def test_burn_zero_ignore_factor_writes_no_ignore():
    out = burn([hline(16.5)], 1.2, G1, ignore_factor=0.0)
    assert IGNORE not in out


def test_burn_per_line_widths_and_ignore_precedence():
    # Thin line at y 8.5 (row 23) and wide line at y 24.5 (row 7).
    lines = [hline(8.5), hline(24.5)]
    out = burn(lines, np.array([0.6, 2.2]), G1, ignore_factor=1.5)
    col = out[:, 16]
    # line at y 8.5 is row 23 (31 - 8 = 23): half 0.6 gives one road row, ignore 0.9 adds none.
    assert col[23] == 1
    # line at y 24.5 is row 7: half 2.2 gives rows 5 to 9, ignore 3.3 m adds rows 4, 10.
    assert np.flatnonzero(col[:16] == 1).tolist() == [5, 6, 7, 8, 9]
    assert np.flatnonzero(col[:16] == IGNORE).tolist() == [4, 10]


def test_burn_overlapping_ignore_does_not_erase_road():
    # Road of the second line (row 14, y 17.5) lies inside the ignore band of the first (row 15).
    out = burn([hline(16.5), hline(17.5)], 0.6, G1, ignore_factor=3.0)
    col = out[:, 16]
    assert col[14] == 1 and col[15] == 1
    assert IGNORE in col and col[13] == IGNORE


def test_burn_empty_input_has_grid_shape():
    out = burn([], 1.0, G1, ignore_factor=2.0)
    assert out.shape == (32, 32) and out.dtype == np.uint8 and not out.any()


def test_burn_line_outside_grid_is_ignored():
    assert not burn([hline(100.0)], 1.2, G1, ignore_factor=2.0).any()


def test_write_mask_round_trip(tmp_path):
    mask = np.zeros((32, 32), np.uint8)
    mask[3, 4] = 1
    mask[5, 6] = IGNORE
    path = tmp_path / "a" / "b" / "m.tif"
    lb._write_mask(path, mask, G1, CRS)
    with rasterio.open(path) as f:
        assert f.dtypes == ("uint8",) and f.crs.to_string() == CRS
        assert f.transform == G1.transform and f.count == 1
        assert (f.read(1) == mask).all()


def write_lines(path, lines, crs="EPSG:4326"):
    gpd.GeoSeries(lines, crs=crs).to_file(path, driver="GeoJSON")


def test_human_lines_reprojects(tmp_path):
    p = tmp_path / "h.geojson"
    write_lines(p, [shapely.LineString([(99.0, 15.0), (99.001, 15.0)])])
    out = human_lines(p, CRS)
    assert out.dtype == object and len(out) == 1
    ref = gpd.GeoSeries([shapely.LineString([(99.0, 15.0), (99.001, 15.0)])], crs="EPSG:4326")
    assert out[0].length == pytest.approx(ref.to_crs(CRS).iloc[0].length)
    assert out[0].length > 100  # metres, not degrees


def test_human_lines_empty_file(tmp_path):
    p = tmp_path / "h.geojson"
    p.write_text('{"type": "FeatureCollection", "features": []}')
    out = human_lines(p, CRS)
    assert len(out) == 0 and out.dtype == object


def test_human_lines_drops_empty_and_null_geometries(tmp_path):
    p = tmp_path / "h.geojson"
    p.write_text(
        '{"type": "FeatureCollection", "features": ['
        '{"type": "Feature", "properties": {}, "geometry": null},'
        '{"type": "Feature", "properties": {}, "geometry":'
        ' {"type": "LineString", "coordinates": [[99.0, 15.0], [99.001, 15.0]]}}]}'
    )
    out = human_lines(p, CRS)
    assert len(out) == 1 and out[0].geom_type == "LineString"


def raw_chip(tmp_path):
    src = tmp_path / "raw.tif"
    write_raw(src)
    with rasterio.open(src) as f:
        bounds = tuple(f.bounds)
    return src, bounds


def chip_task(tmp_path, sets, human=None, cid="AOI_2_Test_img1"):
    src, bounds = raw_chip(tmp_path)
    return {
        "id": cid,
        "src": src,
        "image": tmp_path / "root" / "images" / f"{cid}.tif",
        "labels": tmp_path / "root" / "labels",
        "crs": CRS,
        "grid": lb.chip_grid(bounds, CRS, 0.6),
        "pct": (2, 98),
        "half_width": 1.5,
        "human": human,
        "sets": sets,
    }, bounds


def centre_of(bounds):
    lon, lat = (bounds[0] + bounds[2]) / 2, (bounds[1] + bounds[3]) / 2
    return gpd.GeoSeries([shapely.Point(lon, lat)], crs="EPSG:4326").to_crs(CRS).iloc[0]


def read_mask(task, name):
    with rasterio.open(task["labels"] / name / f"{task['id']}.tif") as f:
        return f.read(1)


def test_process_chip_noise_set_and_road_fraction(tmp_path):
    task, bounds = chip_task(tmp_path, {})
    c = centre_of(bounds)
    line = shapely.LineString([(c.x - 20, c.y), (c.x + 20, c.y)])
    # width 6 m: half width 3 m, ignore band out to 6 m
    task["sets"] = {
        "osm_now_noise": (np.array([line], dtype=object), 3.0, 2.0),
        "osm_now_fixed": (np.array([line], dtype=object), 1.5, 0.0),
    }
    res = lb.process_chip(task)
    assert "road_frac_human_fixed" not in res  # no human file: no human set
    assert not (task["labels"] / "human_fixed").exists()
    noise, fixed = read_mask(task, "osm_now_noise"), read_mask(task, "osm_now_fixed")
    col = noise.shape[1] // 2
    assert (noise[:, col] == 1).sum() == pytest.approx(10, abs=1)  # 6 m / 0.6 m
    assert (noise[:, col] == IGNORE).sum() >= 20  # two bands of about 5 px plus nodata rows
    assert (fixed[:, col] == 1).sum() == pytest.approx(5, abs=1)
    assert IGNORE in noise
    n_valid = res["valid_frac"] * task["grid"].width * task["grid"].height
    assert res["road_frac_osm_now_fixed"] == pytest.approx((fixed == 1).sum() / n_valid, rel=1e-3)
    assert res["road_frac_osm_now_noise"] > res["road_frac_osm_now_fixed"]


def test_process_chip_human_set_uses_fixed_half_width_without_ignore_band(tmp_path):
    task, bounds = chip_task(tmp_path, {})
    lon, lat = (bounds[0] + bounds[2]) / 2, (bounds[1] + bounds[3]) / 2
    human = tmp_path / "human.geojson"
    write_lines(human, [shapely.LineString([(lon - 0.0004, lat), (lon + 0.0004, lat)])])
    task["human"] = human
    task["half_width"] = 1.5
    res = lb.process_chip(task)
    mask = read_mask(task, "human_fixed")
    col = mask.shape[1] // 2
    assert (mask[:, col] == 1).sum() == pytest.approx(5, abs=1)
    with rasterio.open(task["image"]) as f:
        nodata = (f.read() == 0).all(axis=0)
    # ignore exactly where there is no imagery: no band around the road
    assert ((mask == IGNORE) == nodata).all()
    assert res["road_frac_human_fixed"] == pytest.approx(0.1, abs=0.02)  # 3 m of 30 m


def test_process_chip_nodata_overrides_road(tmp_path):
    # A road laid over the no-data border is 255, not 1.
    task, bounds = chip_task(tmp_path, {})
    c = centre_of(bounds)
    line = shapely.LineString([(c.x - 200, c.y), (c.x + 200, c.y)])
    task["sets"] = {"osm_now_fixed": (np.array([line], dtype=object), 1.5, 0.0)}
    lb.process_chip(task)
    mask = read_mask(task, "osm_now_fixed")
    row = np.flatnonzero((mask == 1).any(axis=1))[0]
    assert mask[row, 0] == IGNORE and mask[row, -1] == IGNORE
    assert mask[row, mask.shape[1] // 2] == 1


def test_expected_lists_image_and_label_paths(tmp_path):
    out = lb._expected(tmp_path, "c1", ["a", "b"])
    assert out == [
        tmp_path / "images" / "c1.tif",
        tmp_path / "labels" / "a" / "c1.tif",
        tmp_path / "labels" / "b" / "c1.tif",
    ]


@pytest.fixture
def aoi(tmp_path, monkeypatch):
    """One AOI with three chips: labelled, unlabelled, and not downloaded."""
    cfg = load_data_config("spacenet")
    cfg = OmegaConf.merge(cfg, {"aois": ["tst"]})
    monkeypatch.setattr(lb, "load_data_config", lambda name: cfg)
    monkeypatch.setattr(lb, "ProcessPoolExecutor", lambda n: ThreadPoolExecutor(2))
    raw = tmp_path / "data" / "raw" / "spacenet"
    raw.mkdir(parents=True)
    write_raw(raw / "c1.tif")
    write_raw(raw / "c2.tif")
    src = raw / "c1.tif"
    with rasterio.open(src) as f:
        bounds = tuple(f.bounds)
        size = src.stat().st_size
    lon, lat = (bounds[0] + bounds[2]) / 2, (bounds[1] + bounds[3]) / 2
    write_lines(raw / "c1.geojson", [shapely.LineString([(lon - 3e-4, lat), (lon + 3e-4, lat)])])
    box = shapely.box(*bounds)
    index = gpd.GeoDataFrame(
        {
            "id": ["c1", "c2", "c3"],
            "raw_image": ["c1.tif", "c2.tif", "c3.tif"],
            "raw_size": [size, size, size],
            "raw_label": ["c1.geojson", None, None],
            "lon": lon,
            "lat": lat,
        },
        geometry=[box, box, box],
        crs="EPSG:4326",
    )
    monkeypatch.setattr(lb, "chip_index", lambda key, zoom: index)
    monkeypatch.setattr(lb, "aoi_crs", lambda idx: CRS)
    # an OSM road 2.7 m north of the centre with width 6 m, in both snapshots
    d = 2.7 * (PX_LAT / 0.3)  # metres to degrees of latitude at this scale: 0.3 m per PX_LAT
    way = shapely.LineString([(lon - 3e-4, lat + d), (lon + 3e-4, lat + d)])
    roads = gpd.GeoDataFrame({"width_m": [6.0]}, geometry=[way], crs="EPSG:4326")
    monkeypatch.setattr(lb, "load_roads", lambda key, snap, cfg: roads)
    return tmp_path / "data" / cfg.root


def test_run_writes_label_sets_per_chip(aoi):
    table = lb.run(["tst"], workers=2)
    assert sorted(table["id"]) == ["c1", "c2"]  # c3 has no downloaded image
    assert (table["aoi"] == "tst").all() and (table["crs"] == CRS).all()
    labels = aoi / "labels"
    osm = {"osm_date_fixed", "osm_date_noise", "osm_now_fixed", "osm_now_noise"}
    assert {p.name for p in labels.iterdir()} == osm | {"human_fixed", "human_w12"}
    for name in ("human_fixed", "human_w12"):  # human_w12 from labels.human_widths_m
        assert (labels / name / "c1.tif").is_file()
        assert not (labels / name / "c2.tif").exists()  # no human label for c2
    for name in osm:
        assert (labels / name / "c1.tif").is_file() and (labels / name / "c2.tif").is_file()
    assert (aoi / "images" / "c1.tif").is_file()
    assert "road_frac_human_fixed" in table.columns


def test_run_noise_label_uses_osm_width_and_fixed_uses_half_width(aoi):
    lb.run(["tst"], workers=2)
    with rasterio.open(aoi / "labels" / "osm_now_fixed" / "c1.tif") as f:
        fixed = f.read(1)
    with rasterio.open(aoi / "labels" / "osm_now_noise" / "c1.tif") as f:
        noise = f.read(1)
    col = fixed.shape[1] // 2
    assert (fixed[:, col] == 1).sum() == pytest.approx(5, abs=1)  # 3 m / 0.6 m
    assert (noise[:, col] == 1).sum() == pytest.approx(10, abs=1)  # 6 m / 0.6 m
    assert (noise == IGNORE).sum() > (fixed == IGNORE).sum()
    assert ((fixed == 1) <= (noise == 1)).all()  # the wider noise road contains the fixed road


def test_run_reuses_outputs_and_force_recomputes(aoi, monkeypatch):
    first = lb.run(["tst"], workers=2)

    def boom(task):
        raise AssertionError("recomputed")

    monkeypatch.setattr(lb, "process_chip", boom)
    again = lb.run(["tst"], workers=2)  # nothing to do: no task is submitted
    assert list(again["id"]) == list(first["id"])
    with pytest.raises(AssertionError):
        lb.run(["tst"], workers=2, force=True)


def test_run_recomputes_chip_with_missing_label_file(aoi):
    lb.run(["tst"], workers=2)
    target = aoi / "labels" / "osm_now_noise" / "c2.tif"
    target.unlink()
    lb.run(["tst"], workers=2)
    assert target.is_file()


def test_run_without_downloaded_chips_fails(aoi):
    for p in (aoi.parent / "raw" / "spacenet").glob("*.tif"):
        p.unlink()
    with pytest.raises(RuntimeError, match="no chips processed"):
        lb.run(["tst"], workers=2)


def test_centerlines_clip_to_valid_footprint(aoi):
    lb.run(["tst"], workers=2)
    out = lb.centerlines()
    assert out["id"].tolist() == ["c1"]  # only c1 has human labels
    line = shapely.from_wkb(out["wkb"].iloc[0])
    assert line.geom_type == "MultiLineString" and not line.is_empty
    table = gpd.read_parquet(aoi / "processed.parquet").to_crs(CRS)
    fp = table.set_index("id").geometry["c1"]
    assert fp.buffer(0.01).contains(line)  # clipped to the valid footprint
    full = human_lines(aoi.parent / "raw" / "spacenet" / "c1.geojson", CRS)[0]
    assert line.length <= full.length + 1e-6
    again = lb.centerlines()  # cached table
    assert again["wkb"].iloc[0] == out["wkb"].iloc[0]
    assert pd.read_parquet(aoi / "centerlines.parquet").shape[0] == 1
