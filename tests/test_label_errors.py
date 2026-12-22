"""Unit tests of the E-A10 label sets in orx.data.label_errors."""

from concurrent.futures import ThreadPoolExecutor

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
import shapely
from omegaconf import OmegaConf
from rasterio.transform import from_origin

from orx.ablate import load_matrix
from orx.config import load_config
from orx.data import label_errors as le
from orx.data.labels import IGNORE, _write_mask, burn
from orx.data.tiles import Grid

CRS = "EPSG:32611"
GSD = 0.6
N = 200  # 120 m
X0, Y0 = 500000.0, 3700000.0
GRID = Grid(from_origin(X0, Y0, GSD, GSD), N, N)
EDGE = 180  # first column of the 255 strip, 108 m from the left edge
HALF = 2.0
SETTINGS = OmegaConf.create({"window_m": 10.0, "max_angle_deg": 45, "step_m": 1.0})


def line(*xy):
    return shapely.LineString(xy)


def road(depth, start=0.0, end=120.0):
    """A west to east road, `depth` metres south of the top edge."""
    return line((X0 + start, Y0 - depth), (X0 + end, Y0 - depth))


HUMAN = [road(30), road(60, 10, 90)]  # A, and C that OSM misses
OSM = [road(36), road(90, 20, 70)]  # A moved by 6 m, and B that only OSM has


def test_pieces_cuts_to_the_step():
    p = le.pieces([line((0, 0), (10, 0))], 1.0)
    assert len(p) == 10
    assert shapely.length(p).sum() == pytest.approx(10)


def test_pieces_does_not_join_parts():
    multi = shapely.MultiLineString([[(0, 0), (2, 0)], [(5, 0), (7, 0)]])
    p = le.pieces([multi], 1.0)
    assert len(p) == 4
    assert shapely.length(p).max() == pytest.approx(1)


@pytest.mark.parametrize("lines", [[], [line((1, 1), (1, 1))]])
def test_pieces_of_nothing(lines):
    assert len(le.pieces(lines, 1.0)) == 0


def near_share(a, b):
    return le.shared(le.pieces([a], 1.0), le.pieces(b, 1.0), 10.0, 45)


def test_shared_uses_window_and_direction():
    main = [line((0, 0), (100, 0))]
    assert near_share(line((0, 5), (100, 5)), main).all()
    assert near_share(line((100, 5), (0, 5)), main).all()
    assert not near_share(line((0, 15), (100, 15)), main).any()
    assert not near_share(line((50, 0), (50, 40)), main).any()
    assert not near_share(line((0, 5), (100, 5)), []).any()


def write_sources(labels, human, osm):
    """The label sets of both sources, with a 255 strip at the right edge."""
    for name, lines in {"human_fixed": human, "osm_now_fixed": osm}.items():
        mask = burn(lines, HALF, GRID)
        mask[:, EDGE:] = IGNORE
        _write_mask(labels / name / "c1.tif", mask, GRID, CRS)


def task(labels, human, osm):
    return {
        "id": "c1",
        "aoi": "tst",
        "labels": labels,
        "half_width": HALF,
        "settings": SETTINGS,
        "human": human,
        "near": np.asarray(human, dtype=object),
        "osm": np.asarray(osm, dtype=object),
    }


def read(path):
    with rasterio.open(path) as src:
        return src.read(1)


def at(mask, depth, x=40.0):
    return mask[int(depth / GSD), int(x / GSD)]


def test_process_chip_recombines_the_sources(tmp_path):
    write_sources(tmp_path, HUMAN, OSM)
    row = le.process_chip(task(tmp_path, HUMAN, OSM))
    offset = read(tmp_path / "human_offset" / "c1.tif")
    extra = read(tmp_path / "human_missing_extra" / "c1.tif")
    # Depths 30 and 36: human and OSM position of A. 60: C. 90: B.
    assert [at(offset, d) for d in (30, 36, 60, 90)] == [0, 1, 1, 0]
    assert [at(extra, d) for d in (30, 36, 60, 90)] == [1, 0, 0, 1]
    for mask in (offset, extra):
        assert (mask[:, EDGE:] == IGNORE).all()
        assert (mask[:, :EDGE] != IGNORE).all()
    lengths = {"human_shared_m": 108, "human_only_m": 80, "osm_shared_m": 108, "osm_only_m": 50}
    for key, value in lengths.items():
        assert row[key] == pytest.approx(value, abs=2), key
    assert row["valid_px"] == N * EDGE
    assert row["road_px_human_offset"] == (offset == 1).sum()
    assert row["road_px_human_missing_extra"] == (extra == 1).sum()
    assert row["differs_px_human_fixed"] <= 5 and row["differs_px_osm_now_fixed"] <= 5


def test_process_chip_counts_pixels_that_differ_from_the_label_set(tmp_path):
    write_sources(tmp_path, HUMAN, [road(38), OSM[1]])  # the drawn road A lies 2 m from its line
    row = le.process_chip(task(tmp_path, HUMAN, OSM))
    assert row["differs_px_human_fixed"] <= 5
    assert row["differs_px_osm_now_fixed"] > EDGE


def test_process_chip_without_roads(tmp_path):
    write_sources(tmp_path, [], [])
    row = le.process_chip(task(tmp_path, [shapely.MultiLineString()], []))
    for name in le.SETS:
        assert not read(tmp_path / name / "c1.tif")[:, :EDGE].any()
    assert all(v == 0 for k, v in row.items() if k.endswith("_m") or "_px_" in k)


def test_draw_of_all_pieces_matches_burn():
    bend = line((X0 + 10, Y0 - 100), (X0 + 50, Y0 - 100), (X0 + 80, Y0 - 70))
    drawn = le.draw(le.pieces([bend], 1.0), HALF, GRID)
    assert (drawn != burn([bend], HALF, GRID)).sum() <= 5


def test_run_writes_caches_and_forces(tmp_path, monkeypatch):
    m = load_matrix("e_a10")
    cfg = load_config("p3_b0_offset").data
    monkeypatch.setenv("ORX_DATA_DIR", str(tmp_path / "data"))
    results = tmp_path / "results"
    (results / "data").mkdir(parents=True)
    pd.DataFrame({"id": ["c1"], "aoi": ["tst"]}).to_csv(results / "data" / "chips.csv")
    root = tmp_path / "data" / cfg.root
    write_sources(root / "labels", HUMAN, OSM)
    wkb = shapely.to_wkb(shapely.MultiLineString(HUMAN))
    centers = pd.DataFrame({"id": ["c1"], "crs": [CRS], "wkb": [wkb]})
    manifest = pd.DataFrame({"id": ["c1", "c2"], "aoi": "tst", "split": ["train", "val"]})
    calls = []
    original = le.process_chip
    monkeypatch.setattr(le, "results_dir", lambda: results)
    monkeypatch.setattr(le, "track_a_manifest", lambda data: manifest)
    monkeypatch.setattr(le, "centerlines", lambda: centers)
    monkeypatch.setattr(le, "load_roads", lambda *a: gpd.GeoDataFrame(geometry=OSM, crs=CRS))
    monkeypatch.setattr(le, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr(le, "process_chip", lambda t: calls.append(t["id"]) or original(t))

    first = le.run(m)
    assert calls == ["c1"]
    assert all((root / "labels" / s / "c1.tif").is_file() for s in le.SETS)
    assert (results / m.name / "labels.csv").is_file()
    second = le.run(m)
    assert calls == ["c1"]
    pd.testing.assert_frame_equal(first, second, check_dtype=False, rtol=1e-5)
    le.run(m, force=True)
    assert calls == ["c1", "c1"]
