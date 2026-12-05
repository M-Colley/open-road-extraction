import math

import numpy as np
import pytest
import rasterio
import shapely
from rasterio.transform import from_origin
from rasterio.warp import transform_bounds

from orx.data.tiles import (
    chip_grid,
    chip_id,
    prepare_image,
    stretch,
    valid_footprint,
)

CRS = "EPSG:32647"
PX_LON, PX_LAT = 2.79e-6, 2.713e-6  # 0.3 m near latitude 15


@pytest.fixture(autouse=True)
def _env(tmp_path, monkeypatch):
    monkeypatch.setenv("ORX_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("ORX_ROOT", str(tmp_path / "repo"))


def write_raw(path, size=120, border=10):
    """3-band uint16 GeoTIFF in EPSG:4326 with a zero (no data) border."""
    rng = np.random.default_rng(0)
    arr = rng.integers(100, 1000, (3, size, size)).astype(np.uint16)
    arr[:, :border] = 0
    arr[:, -border:] = 0
    arr[:, :, :border] = 0
    arr[:, :, -border:] = 0
    profile = {
        "driver": "GTiff",
        "width": size,
        "height": size,
        "count": 3,
        "dtype": "uint16",
        "crs": "EPSG:4326",
        "transform": from_origin(99.0, 15.0, PX_LON, PX_LAT),
    }
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(arr)


def test_chip_id():
    assert chip_id("SN3_roads_train_AOI_2_Vegas_PS-RGB_img1.tif") == "AOI_2_Vegas_img1"
    assert chip_id("SN5_roads_train_AOI_7_Moscow_PS-RGB_chip100.tif") == "AOI_7_Moscow_chip100"
    name = "SN3_roads_train_AOI_2_Vegas_geojson_roads_speed_img1.geojson"
    assert chip_id(name) == "AOI_2_Vegas_img1"
    with pytest.raises(ValueError, match="not a SpaceNet road chip"):
        chip_id("something.tif")


def test_chip_grid():
    bounds = (-115.1003, 36.1001, -115.0951, 36.1049)
    grid = chip_grid(bounds, "EPSG:32611", 0.6)
    x0, y1 = grid.transform.c, grid.transform.f
    assert x0 / 0.6 == pytest.approx(round(x0 / 0.6), abs=1e-6)
    assert y1 / 0.6 == pytest.approx(round(y1 / 0.6), abs=1e-6)
    left, bottom, right, top = transform_bounds("EPSG:4326", "EPSG:32611", *bounds, densify_pts=21)
    gl, gb, gr, gt = grid.bounds
    assert gl <= left and gb <= bottom and gr >= right and gt >= top
    assert left - gl < 0.6 + 1e-6 and gt - top < 0.6 + 1e-6


def test_stretch():
    base = np.arange(100, dtype=np.float32).reshape(10, 10)
    arr = np.stack([base, base * 2 + 5, base[::-1]])
    valid = np.ones((10, 10), bool)
    valid[0, :3] = False
    out, lo, hi = stretch(arr, valid, (2, 98))
    np.testing.assert_allclose(lo, np.percentile(arr[:, valid], 2, axis=1))
    np.testing.assert_allclose(hi, np.percentile(arr[:, valid], 98, axis=1))
    assert np.isnan(out[:, ~valid]).all()
    assert np.isfinite(out[:, valid]).all()
    assert out[:, valid].min() == 0.0 and out[:, valid].max() == 1.0


def test_stretch_all_invalid():
    arr = np.ones((3, 4, 4), np.float32)
    out, lo, hi = stretch(arr, np.zeros((4, 4), bool), (2, 98))
    assert np.isnan(out).all()
    assert lo.tolist() == [0, 0, 0] and hi.tolist() == [1, 1, 1]


def test_prepare_image_and_footprint(tmp_path):
    src = tmp_path / "raw.tif"
    write_raw(src)
    with rasterio.open(src) as f:
        bounds = tuple(f.bounds)
    grid = chip_grid(bounds, CRS, 0.6)
    dst = tmp_path / "out" / "img.tif"
    stats = prepare_image(src, dst, CRS, grid, (2, 98))
    valid = stats.pop("valid")
    assert set(stats) == {f"p_{k}_b{i}" for k in ("lo", "hi") for i in range(3)}
    assert all(stats[f"p_lo_b{i}"] < stats[f"p_hi_b{i}"] for i in range(3))
    with rasterio.open(dst) as f:
        img = f.read()
        assert f.dtypes == ("uint8",) * 3
        assert f.crs.to_string() == CRS
        assert f.nodata == 0
        assert (f.width, f.height) == (grid.width, grid.height)
    assert valid.shape == img.shape[1:]
    assert 0 < valid.sum() < valid.size
    assert (img[:, valid] >= 1).all()
    assert (img[:, ~valid] == 0).all()
    assert img[:, 0, 0].tolist() == [0, 0, 0]
    assert (img[:, valid.shape[0] // 2, valid.shape[1] // 2] >= 1).all()
    # the data window is 100 px of 0.3 m
    assert valid.sum() * 0.36 == pytest.approx((100 * 0.3) ** 2, rel=0.15)

    fp = valid_footprint(valid, grid.transform, tolerance=0.6)
    assert shapely.is_valid(fp)
    assert fp.area == pytest.approx(valid.sum() * 0.36, rel=0.05)
    assert math.isclose(valid_footprint(np.zeros((4, 4), bool), grid.transform, 0.6).area, 0)
