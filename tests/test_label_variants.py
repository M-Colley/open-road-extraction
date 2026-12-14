"""Unit tests of the extra human label sets: `_widen` and `human_variants` in orx.data.labels."""

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
import shapely
from omegaconf import OmegaConf
from rasterio.transform import from_origin

from orx.data import labels as lb
from orx.data.labels import IGNORE, _widen, _write_mask
from orx.data.tiles import Grid

CRS = "EPSG:32611"
GSD = 0.6
N = 40
GRID = Grid(from_origin(500000.0, 3700000.0, GSD, GSD), N, N)
MID_Y = 3700000.0 - N * GSD / 2  # the line runs along the image centre
EPOCH = 1.7e9  # the exFAT temp drive stores times from about 2023


def write_line(path):
    line = shapely.LineString([(500002.0, MID_Y), (500022.0, MID_Y)])
    gpd.GeoDataFrame(geometry=[line], crs=CRS).to_file(path, driver="GeoJSON")


def write_base(path):
    mask = np.zeros((N, N), np.uint8)
    mask[:, 0] = IGNORE
    _write_mask(path, mask, GRID, CRS)


def read(path):
    with rasterio.open(path) as src:
        return src.read(1)


def test_widen_buffers_to_the_target_width(tmp_path):
    base, geo = tmp_path / "base.tif", tmp_path / "lines.geojson"
    write_base(base)
    write_line(geo)
    narrow, wide = tmp_path / "w3.tif", tmp_path / "w12.tif"
    task = {"base": base, "human": geo, "crs": CRS, "todo": [(narrow, 3.0), (wide, 12.0)]}
    assert _widen(task) == 2
    m3, m12 = read(narrow), read(wide)
    assert (m12 == 1).sum() > (m3 == 1).sum()
    col = (m12[:, 20] == 1).sum()
    assert abs(col - 12.0 / GSD) <= 2
    assert abs((m3[:, 20] == 1).sum() - 3.0 / GSD) <= 2
    for m in (m3, m12):
        assert (m[:, 0] == IGNORE).all()
        assert set(np.unique(m)) <= {0, 1, IGNORE}
        assert (m[:, 1:] != IGNORE).all()
    with rasterio.open(wide) as src:
        assert src.transform == GRID.transform and src.crs.to_string() == CRS


@pytest.fixture
def setup(tmp_path, monkeypatch):
    """One chip `c1` of AOI `tst` with a `human_fixed` raster and a raw label."""
    monkeypatch.setenv("ORX_DATA_DIR", str(tmp_path / "data"))
    raw = tmp_path / "raw"
    raw.mkdir()
    write_line(raw / "c1.geojson")
    root = tmp_path / "data" / "spacenet"
    write_base(root / "labels" / "human_fixed" / "c1.tif")
    pd.DataFrame({"id": ["c1"], "aoi": ["tst"], "crs": [CRS]}).to_parquet(
        root / "processed.parquet"
    )
    cfg = OmegaConf.create(
        {
            "root": "spacenet",
            "labels": {"human_widths_m": {"human_w3": 3.0, "human_w12": 12.0}},
            "tile_filter": {"zoom": 18},
        }
    )
    monkeypatch.setattr(lb, "load_data_config", lambda name: cfg)
    monkeypatch.setattr(lb, "raw_dir", lambda: raw)
    index = pd.DataFrame({"id": ["c1"], "raw_label": ["c1.geojson"]})
    monkeypatch.setattr(lb, "chip_index", lambda aoi, zoom=None: index)
    return root, cfg


def test_human_variants_skips_existing_and_forces(setup):
    root, _ = setup
    out = [root / "labels" / s / "c1.tif" for s in ("human_w3", "human_w12")]
    assert lb.human_variants(workers=1) == 2
    assert all(p.is_file() for p in out)
    assert (read(out[1]) == 1).sum() > (read(out[0]) == 1).sum()
    # Backdate one raster to detect rewrites.
    import os

    os.utime(out[0], (EPOCH, EPOCH))
    assert lb.human_variants(workers=1) == 0
    assert out[0].stat().st_mtime == pytest.approx(EPOCH)
    assert lb.human_variants(workers=1, force=True) == 2
    assert out[0].stat().st_mtime > EPOCH + 1e6
    # A missing raster is the only one rewritten without force.
    out[1].unlink()
    assert lb.human_variants(workers=1) == 1
    assert out[1].is_file()


def test_human_variants_skips_chips_without_human_fixed(setup):
    root, _ = setup
    (root / "labels" / "human_fixed" / "c1.tif").unlink()
    assert lb.human_variants(workers=1) == 0
    assert not (root / "labels" / "human_w3" / "c1.tif").exists()


@pytest.mark.parametrize("widths", [None, {}])
def test_human_variants_without_widths_returns_zero(setup, widths):
    root, cfg = setup
    if widths is None:
        del cfg.labels["human_widths_m"]
    else:
        cfg.labels.human_widths_m = widths
    assert lb.human_variants(workers=1) == 0
    assert not (root / "labels" / "human_w3").exists()
