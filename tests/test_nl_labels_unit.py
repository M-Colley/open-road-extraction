"""Unit tests of orx.data.nl_labels: layer rasters of one block, partial labels, and bookkeeping.

Block geometry in the block tests: 64 px at 0.5 m (32 m square) with its origin at (0, 0) in map
units. Row r has its centre at y = 32 - (r + 0.5) / 2, column c at x = (c + 0.5) / 2.
"""

import json
from concurrent.futures import ThreadPoolExecutor

import cv2
import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
import shapely
from omegaconf import OmegaConf
from rasterio.transform import from_origin

from orx.data import nl_labels as nl

pytestmark = [
    pytest.mark.filterwarnings("ignore::rasterio.errors.NotGeoreferencedWarning"),
    pytest.mark.filterwarnings("ignore::FutureWarning"),
]
IGNORE = nl.IGNORE
ROW = {"region": "r", "block": "b0_0", "x0": 0.0, "y0": 0.0, "x1": 32.0, "y1": 32.0}
EMPTY = gpd.GeoDataFrame({"geometry": gpd.GeoSeries([], dtype="geometry")})


def make_cfg(**extra):
    base = {
        "root": "tb",
        "manifest": "manifest.csv",
        "gsd_m": 0.5,
        "block_px": 64,
        "region_blocks": 6,
        "regions": {
            "a": {"kind": "urban", "center": [100.0, 100.0], "split": "train"},
            "b": {"kind": "rural", "center": [900.0, 100.0], "split": "train"},
            "t": {"kind": "urban", "center": [500.0, 900.0], "split": "test"},
        },
        "split": {"val_frac": 0.25, "group_blocks": 3, "min_surface_frac": 0.01, "seed": 0},
        "sampling": {"cell_px": 32, "min_px": 20},
    }
    return OmegaConf.create(base | extra)


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("ORX_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("ORX_ROOT", str(tmp_path / "repo"))
    cfg = make_cfg()
    monkeypatch.setattr(nl, "load_cfg", lambda: cfg)
    monkeypatch.setattr(nl, "ProcessPoolExecutor", lambda *a, **k: ThreadPoolExecutor(2))
    return cfg


def frame(rows, **cols):
    """GeoDataFrame from geometries and per-row attribute lists."""
    return gpd.GeoDataFrame(cols, geometry=list(rows))


def vectors(**given):
    names = [*nl.SURFACES, "onbegroeidterreindeel", "gdr_line", "gdr_area", "gdr_point"]
    return {n: given.get(n, EMPTY) for n in names}


def run_block(monkeypatch, tmp_path, vecs, paint=(), **lab_over):
    """Label one block. `paint` lists (row0, row1, col0, col1) white rectangles on grey."""
    img = np.full((64, 64, 3), 80, np.uint8)
    for r0, r1, c0, c1 in paint:
        img[r0:r1, c0:c1] = 255
    path = tmp_path / "block.png"
    cv2.imwrite(str(path), img)
    monkeypatch.setattr(nl, "image_path", lambda cfg, region, block: path)
    monkeypatch.setattr(nl, "region_vectors", lambda region: vecs)
    lab = nl.label_settings(OmegaConf.create({}))
    lab["shift"] = lab["shift"] | {"radius_px": 2, "min_pixels": 10**9}
    lab |= lab_over
    return nl.block_labels(ROW, lab)


def box(x0, y0, x1, y1):
    return shapely.box(x0, y0, x1, y1)


# Grid, shifts, and image helpers


def test_grid_burn_and_crop():
    g = nl.Grid(0.0, 32.0, 64, 0.5, pad=4)
    assert g.size == 72
    a = g.burn([box(0, 0, 32, 32)])
    assert a.shape == (72, 72)
    assert a[4:68, 4:68].all() and a.sum() == 64 * 64
    assert g.crop(a).all()
    east = g.crop(a, dx=2)  # labels move 2 px east: the first two columns are empty
    assert not east[:, :2].any() and east[:, 2:].all()
    south = g.crop(a, dy=3)
    assert not south[:3].any() and south[3:].all()


def test_grid_burn_skips_missing_and_empty_geometries():
    g = nl.Grid(0.0, 32.0, 64, 0.5, pad=0)
    assert not g.burn([]).any()
    assert not g.burn([None, shapely.Polygon()]).any()
    sliver = box(1.0, 1.0, 1.1, 1.1)  # contains no pixel centre
    assert g.burn([sliver]).sum() == 0
    assert g.burn([sliver], all_touched=True).sum() == 1
    assert g.burn([box(0, 0, 1, 1)], value=7).max() == 7


def test_best_shift_recovers_known_offset():
    rng = np.random.default_rng(0)
    g = nl.Grid(0.0, 20.0, 40, 0.5, pad=5)
    lab = (rng.random((g.size, g.size)) > 0.7).astype(np.uint8)
    for dx, dy in ((2, -1), (-3, 0), (0, 0)):
        resp = g.crop(lab, dx, dy).astype(np.float32)
        out = nl.best_shift(resp, lab, g, radius=3)
        assert (out["dx"], out["dy"]) == (dx, dy)
        assert out["ncc"] == pytest.approx(1.0, abs=1e-4)
        assert out["ncc0"] <= out["ncc"]
    assert nl.best_shift(g.crop(lab, 3, 3).astype(np.float32), lab, g, 3)["inside"] is False


def test_tophat_keeps_thin_bright_structures_only():
    gray = np.full((40, 40), 50, np.uint8)
    gray[20, 10:30] = 200  # 1 px line
    gray[5:30, 32:38] = 120  # 6 px wide: larger than a radius 2 element (5 px)
    th = nl.tophat(gray, 2)
    assert (th[20, 12:28] == 150).all()
    assert th[0, 0] == 0
    assert (th[10:25, 33:37] == 0).all()  # the wide bar is opened away from its core


def test_refine_otsu_and_floor():
    th = np.zeros((10, 10), np.float32)
    corridor = np.zeros((10, 10), bool)
    corridor[:, :5] = True
    th[:3, :5] = 150.0
    paint, t = nl.refine(th, corridor, 20.0)
    assert 20.0 <= t <= 150.0
    assert paint.sum() == 15 and paint[:3, :5].all() and not paint[:, 5:].any()
    # Otsu below the floor: the floor wins
    th2 = np.zeros((10, 10), np.float32)
    th2[:3, :5] = 6.0
    paint2, t2 = nl.refine(th2, corridor, 20.0)
    assert t2 == 20.0 and not paint2.any()


def test_refine_small_or_flat_corridor_uses_floor():
    th = np.full((10, 10), 90.0, np.float32)
    small = np.zeros((10, 10), bool)
    small[0, :10] = True  # 10 values: fewer than 20
    paint, t = nl.refine(th, small, 20.0)
    assert t == 20.0 and paint.sum() == 10
    flat = np.ones((10, 10), bool)  # constant values
    paint, t = nl.refine(th, flat, 20.0)
    assert t == 20.0 and paint.all()
    empty, t = nl.refine(th, np.zeros((10, 10), bool), 33.0)
    assert t == 33.0 and not empty.any()


def test_label_settings_overrides_without_mutating_defaults():
    before = json.dumps(nl.DEFAULTS, sort_keys=True)
    lab = nl.label_settings(OmegaConf.create({"labels": {"tol_m": 0.5}}))
    assert lab["tol_m"] == 0.5 and lab["min_contrast"] == nl.DEFAULTS["min_contrast"]
    lab["shift"]["radius_px"] = 99
    assert json.dumps(nl.DEFAULTS, sort_keys=True) == before
    assert nl.label_settings(OmegaConf.create({}))["tol_m"] == nl.DEFAULTS["tol_m"]


def test_level_types_and_clip_helpers():
    df = frame([box(0, 0, 1, 1)] * 3, type=["a", None, "c"], relatieve_hoogteligging=[1, None, -1])
    assert nl._level(df).tolist() == [1, 0, -1]
    assert nl._types(df)[0::2] == ["a", "c"]
    plain = frame([box(0, 0, 1, 1)])
    assert nl._level(plain).tolist() == [0] and nl._types(plain) == [""]
    two = frame([box(0, 0, 1, 1), box(10, 10, 11, 11)])
    assert len(nl._clip(two, box(9, 9, 12, 12))) == 1
    assert nl._clip(EMPTY, box(0, 0, 1, 1)) is EMPTY


# Surface layer L0


def test_surface_drivable_transition_and_other(env, monkeypatch, tmp_path):
    wd = frame(
        [box(0, 10, 32, 22), box(0, 22, 32, 24), box(0, 4, 32, 8)],
        functie=["rijbaan lokale weg", "transitie", "fietspad"],
        bronhouder=["G0363"] * 3,
        relatieve_hoogteligging=[0, 0, 0],
    )
    out, stats = run_block(monkeypatch, tmp_path, vectors(wegdeel=wd))
    assert out.shape == (5, 64, 64) and out.dtype == np.uint8
    surface = out[0]
    assert (surface[20:44] == 1).all()  # y 10 to 22: 24 rows
    assert (surface[16:20] == IGNORE).all()  # transition strip y 22 to 24
    assert (surface[:16] == 0).all() and (surface[44:] == 0).all()  # fietspad is not drivable
    assert stats["surface_pos"] == 24 * 64 and stats["surface_ign"] == 4 * 64
    assert stats["paved_frac"] == pytest.approx(44 / 64)  # y 3 to 25 with the 1 m margin
    assert stats["rws_frac"] == 0.0


def test_surface_levels_hide_roads_and_negative_levels_are_skipped(env, monkeypatch, tmp_path):
    wd = frame(
        [box(0, 0, 32, 32), box(0, 28, 32, 32), box(0, 0, 32, 32)],
        functie=["rijbaan lokale weg", "transitie", "fietspad"],
        bronhouder=["x"] * 3,
        relatieve_hoogteligging=[0, np.nan, -1],  # NaN counts as ground level; -1 is skipped
    )
    bridge = frame([box(0, 12, 32, 20)], relatieve_hoogteligging=[1])
    tunnel = frame([box(0, 0, 32, 8)], relatieve_hoogteligging=[-1])
    out, _ = run_block(
        monkeypatch,
        tmp_path,
        vectors(wegdeel=wd, overbruggingsdeel=bridge, kunstwerkdeel_vlak=tunnel),
    )
    s = out[0]
    assert (s[24:40] == 0).all()  # the bridge at level 1 hides the carriageway below it
    assert (s[:24] == 1).all() and (s[40:] == 1).all()  # drivable wins over the same-level strip


# Marking layers L1 to L4: known and unknown pixels


@pytest.fixture
def marked(env, monkeypatch, tmp_path):
    ms = lambda d: pd.Timestamp(d).value // 10**6  # noqa: E731
    wd = frame(
        [box(0, 10, 32, 22), box(0, 22, 32, 24), box(0, 4, 32, 8)],
        functie=["rijbaan lokale weg", "transitie", "fietspad"],
        bronhouder=["G0363"] * 3,
        relatieve_hoogteligging=[0, 0, 0],
    )
    lines = frame(
        [
            shapely.LineString([(2, 16), (30, 16)]),  # lane line, 15 cm
            shapely.LineString([(20, 28), (28, 28)]),  # stop line laid after the cut-off
            shapely.LineString([(4, 28), (12, 28)]),  # calibration line: no layer
        ],
        type=["Doorgetrokken", "Stopstreep 30/20 cm.", "Calibratiestreep"],
        datumaanleg=[ms("2020-01-01"), ms("2026-06-01"), ms("2020-01-01")],
    )
    areas = frame(
        [box(20, 18, 24, 20), box(2, 26, 4, 28)],
        type=["Voetgangersoversteekplaats", "Haaientanden"],
        datumaanleg=[ms("2020-01-01")] * 2,
    )
    points = frame(
        [shapely.Point(10, 13), shapely.Point(26, 28), shapely.Point(5, 29)],
        type=["Pijl rechtdoor 5,0 m.", "Fietssymbool", "Wegdekreflector"],
        rotatie=[90.0, 0.0, 0.0],
        datumaanleg=[ms("2020-01-01")] * 3,
    )
    vecs = vectors(wegdeel=wd, gdr_line=lines, gdr_area=areas, gdr_point=points)
    paint = [(31, 33, 10, 51), (37, 39, 22, 28)]  # lane paint and arrow paint
    return run_block(monkeypatch, tmp_path, vecs, paint=paint)


def test_marking_layers_unknown_on_paved_ground_known_elsewhere(marked):
    out, _ = marked
    for k in (1, 2, 3, 4):
        assert (out[k][:6, 10] == 0).all()  # grass beyond the margin: known, no marking
        assert (out[k][14:25, 30] == IGNORE).all()  # paved, no GDR object: unknown
        assert (out[k][58:, 30] == 0).all()


def test_lane_line_paint_inside_corridor(marked):
    out, stats = marked
    line = out[1]
    assert (line[31:33, 10:51] == 1).all()  # the painted part of the corridor
    assert (line[31:33, 4:10] == 0).all() and (line[31:33, 51:60] == 0).all()
    assert (line[31:33, 3] == IGNORE).all()  # outside the corridor on paved ground
    assert (line == 1).sum() == 2 * 41
    assert stats["thresh_line"] >= 20.0
    assert stats["line_pos"] == 82


def test_crossing_area_is_positive_and_makes_other_layers_known(marked):
    out, _ = marked
    assert (out[2][24:28, 40:48] == 1).all()
    assert (out[2] == 1).sum() == 4 * 8
    for k in (1, 3, 4):
        assert (out[k][24:28, 40:48] == 0).all()  # paved, but GDR inventories its crossing
    assert (out[2][24:28, 30] == IGNORE).all()  # next to it is unknown again


def test_arrow_box_is_known_and_paint_is_positive(marked):
    out, stats = marked
    assert (out[4][37:39, 22:28] == 1).all()
    assert (out[4][37:39, 19:22] == 0).all() and (out[4][37:39, 28:31] == 0).all()
    assert (out[4] == 1).sum() == 12
    assert (out[1][37:39, 19:31] == 0).all()  # other layers are known inside the arrow box too
    assert stats["thresh_arrow"] >= 20.0
    assert stats["thresh_stop"] == 20.0  # no stop corridor: the contrast floor


def test_late_calibration_and_unknown_markings_are_ignored(marked):
    out, _ = marked
    for k in (1, 2, 3, 4):
        # A stop line laid after the cut-off is unknown on otherwise known ground.
        assert (out[k][7:9, 40:46] == IGNORE).all()
        assert out[k][6, 42] == 0 and out[k][9, 42] == 0
        assert (out[k][7:9, 16] == IGNORE).all()  # calibration line outside paved ground
        assert out[k][6, 16] == 0 and out[k][9, 16] == 0
        assert out[k][9, 5] == IGNORE  # Haaientanden area outside paved ground
        assert out[k][9, 10] == 0
        assert (out[k][4:12, 52] == IGNORE).all()  # disc of the cycle symbol, radius 2 m
        assert out[k][3, 52] == 0 and out[k][12, 52] == 0
        assert out[k][5, 10] == 0  # the skipped road reflector leaves its surroundings known


# Partial labels from Rijkswaterstaat parts


def test_unexplained_paint_on_rws_road_is_unknown(env, monkeypatch, tmp_path):
    wd = frame(
        [box(0, 8, 32, 24)],
        functie=["rijbaan autosnelweg"],
        bronhouder=[nl.RWS],
        relatieve_hoogteligging=[0],
    )
    out, stats = run_block(monkeypatch, tmp_path, vectors(wegdeel=wd), paint=[(30, 32, 20, 40)])
    for k in (1, 2, 3, 4):
        assert (out[k][28:34, 18:42] == IGNORE).all()  # 2 px of paint grown by 2 px
        assert out[k][27, 30] == 0 and out[k][34, 30] == 0 and out[k][30, 10] == 0
    assert stats["unexplained_px"] == 6 * 24
    assert stats["rws_frac"] == pytest.approx(0.5) and stats["paved_frac"] == pytest.approx(0.5625)
    assert (out[0][16:48] == 1).all()


def test_paint_on_rws_road_without_paint_is_known_background(env, monkeypatch, tmp_path):
    wd = frame(
        [box(0, 8, 32, 24)],
        functie=["rijbaan autosnelweg"],
        bronhouder=[nl.RWS],
        relatieve_hoogteligging=[0],
    )
    out, stats = run_block(monkeypatch, tmp_path, vectors(wegdeel=wd))
    assert stats["unexplained_px"] == 0
    for k in (1, 2, 3, 4):
        assert (out[k][16:48] == 0).all()  # Rijkswaterstaat part: known without GDR objects
        assert (out[k][14:16] == IGNORE).all()  # the 1 m margin of paved ground is not


def test_municipal_road_keeps_paint_unknown(env, monkeypatch, tmp_path):
    wd = frame(
        [box(0, 8, 32, 24)],
        functie=["rijbaan lokale weg"],
        bronhouder=["G0599"],
        relatieve_hoogteligging=[0],
    )
    out, _ = run_block(monkeypatch, tmp_path, vectors(wegdeel=wd), paint=[(30, 32, 20, 40)])
    for k in (1, 2, 3, 4):
        assert (out[k][16:48] == IGNORE).all()  # paved ground without RWS or GDR objects


def test_paved_terrain_is_unknown_and_grass_is_known(env, monkeypatch, tmp_path):
    ob = frame(
        [box(8, 8, 16, 16), box(20, 8, 28, 16)],
        fysiek_voorkomen=["erf", "gras"],
    )
    out, _ = run_block(monkeypatch, tmp_path, vectors(onbegroeidterreindeel=ob))
    assert (out[0] == 0).all()  # terrain is never carriageway
    for k in (1, 2, 3, 4):
        assert (out[k][32:48, 16:32] == IGNORE).all()  # yard plus 1 m margin
        assert out[k][29, 24] == 0 and out[k][50, 24] == 0 and out[k][40, 13] == 0
        assert (out[k][30:50, 40:56] == 0).all()  # grass


def test_empty_block_has_zero_stats(env, monkeypatch, tmp_path):
    out, stats = run_block(monkeypatch, tmp_path, vectors())
    assert not out.any()
    assert stats["surface_pos"] == 0 and stats["arrow_ign"] == 0
    assert stats["bgt_reliable"] is False and stats["gdr_reliable"] is False
    assert stats["gdr_pixels"] == 0 and stats["bgt_applied"] is False


def test_shift_is_estimated_but_not_applied_by_default(env, monkeypatch, tmp_path):
    wd = frame(
        [box(0, 10, 32, 22)],
        functie=["rijbaan lokale weg"],
        bronhouder=["x"],
        relatieve_hoogteligging=[0],
    )
    paint = [(20, 21, 0, 64), (43, 44, 0, 64)]  # edges of the carriageway in the image
    over = {"shift": nl.DEFAULTS["shift"] | {"radius_px": 2, "min_pixels": 50}}
    out, stats = run_block(monkeypatch, tmp_path, vectors(wegdeel=wd), paint=paint, **over)
    assert stats["bgt_pixels"] >= 50 and not np.isnan(stats["bgt_ncc"])
    assert stats["bgt_applied"] is False
    assert (out[0][20:44] == 1).all()  # labels stay on the registered geometry


# Bookkeeping


def test_task_caches_by_settings(env, monkeypatch, tmp_path):
    calls = []

    def fake(row, lab):
        calls.append(row["block"])
        return np.ones((5, 64, 64), np.uint8), {"block": row["block"], "region": row["region"]}

    monkeypatch.setattr(nl, "block_labels", fake)
    lab = nl.label_settings(env)
    first = nl._task((ROW, lab, False))
    path = nl.label_path(env, "r", "b0_0")
    assert path.is_file() and path.with_suffix(".json").is_file()
    with rasterio.open(path) as f:
        assert f.count == 5 and f.descriptions == nl.LAYERS and f.crs.to_epsg() == 28992
        assert f.transform == from_origin(0.0, 32.0, 0.5, 0.5)
    assert first["settings"] == lab
    nl._task((ROW, lab, False))
    assert calls == ["b0_0"]  # cached
    nl._task((ROW, lab, True))
    assert len(calls) == 2  # force
    nl._task((ROW, lab | {"tol_m": 0.3}, False))
    assert len(calls) == 3  # other settings


def test_block_groups_count_from_each_regions_first_block():
    blocks = pd.DataFrame(
        {
            "region": ["a", "a", "a", "a", "b", "b"],
            "bx": [-5, -3, -2, 0, 100, 103],
            "by": [2, 2, 5, 2, 7, 7],
        }
    )
    g = nl.block_groups(blocks, 3)
    assert g.tolist() == ["a/0/0", "a/0/0", "a/1/1", "a/1/0", "b/0/0", "b/1/0"]


def test_write_manifest_drops_blocks_with_little_surface(env, tmp_path):
    (tmp_path / "data" / "tb").mkdir(parents=True)
    blocks = nl.all_blocks(env)
    assert len(blocks) == 3 * 36
    surface = np.full(len(blocks), 100)  # threshold: 1% of 64 * 64 = 40.96 px
    surface[0], surface[1] = 40, 41
    stats = blocks[["region", "block"]].assign(surface_pos=surface)
    man = nl.write_manifest(env, stats)
    assert len(man) == len(blocks) - 1
    assert blocks.block[0] not in set(man.block[man.region == blocks.region[0]])
    assert blocks.block[1] in set(man.block)
    first = man.iloc[0]
    assert first["id"] == f"{first.region}/{first.block}"
    assert first["image"] == f"images/{first.region}/{first.block}.jpg"
    assert first["mask"] == f"labels/{first.region}/{first.block}.tif"
    assert set(man.split[man.region == "t"]) == {"test"}
    for r in ("a", "b"):
        counts = man[man.region == r].split.value_counts()
        assert (counts["val"] <= 9 and counts["val"] % 9 == 0) or counts["val"] == 8
    written = pd.read_csv(tmp_path / "data" / "tb" / "manifest.csv")
    assert list(written.columns) == ["id", "image", "mask", "split", "region", "block", "bx", "by"]
    assert len(written) == len(man)


def write_stack(path, stack):
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=stack.shape[1],
        width=stack.shape[2],
        count=stack.shape[0],
        dtype="uint8",
    ) as dst:
        dst.write(stack)


def manifest_of(env, tmp_path, stacks, splits):
    base = tmp_path / "data" / env.root
    rows = []
    for i, (stack, split) in enumerate(zip(stacks, splits, strict=True)):
        write_stack(base / f"labels/r/b{i}_0.tif", stack)
        rows.append(
            {
                "id": f"r/b{i}_0",
                "image": f"images/r/b{i}_0.jpg",
                "mask": f"labels/r/b{i}_0.tif",
                "split": split,
                "region": "r",
                "block": f"b{i}_0",
            }
        )
    pd.DataFrame(rows).to_csv(base / env.manifest, index=False)
    return base


def test_background_windows_need_no_surface_and_no_unknown_lane_labels(env, tmp_path):
    a = np.zeros((5, 64, 64), np.uint8)
    a[0, :, 40:] = 1  # carriageway on the right
    b = np.zeros((5, 64, 64), np.uint8)
    b[1, 5, 5] = IGNORE  # one unknown lane pixel
    c = np.zeros((5, 64, 64), np.uint8)  # validation block: not used
    base = manifest_of(env, tmp_path, [a, b, c], ["train", "train", "val"])
    out = nl.background_csv(px=32, workers=1)
    df = pd.read_csv(out)
    # window starts are linspace(0, 32, 4) = 0, 11, 21, 32
    assert out == base / "backgrounds.csv"
    got = df[df.block == "b0_0"]
    assert sorted(got.x.unique()) == [0] and sorted(got.y) == [0, 11, 21, 32]
    other = df[df.block == "b1_0"]
    assert len(other) == 15  # only the window at (0, 0) contains pixel (5, 5)
    assert not ((other.x == 0) & (other.y == 0)).any()
    assert "b2_0" not in set(df.block)
    assert list(df.columns) == ["image", "x", "y", "region", "block"]
    out.write_text("cached")
    assert nl.background_csv(px=32, workers=1).read_text() == "cached"
    assert len(pd.read_csv(nl.background_csv(px=32, workers=1, force=True))) == 19


def test_centroids_csv_caches_and_follows_settings(env, tmp_path, monkeypatch):
    s = np.zeros((5, 64, 64), np.uint8)
    s[1, 4:11, 4:11] = 1  # 49 px in cell (0, 0)
    s[3, 50:52, 50:55] = 1  # 10 px: below min_px
    base = manifest_of(env, tmp_path, [s], ["train"])
    out = nl.centroids_csv(workers=1)
    df = pd.read_csv(out)
    assert df.to_dict("records") == [{"id": "r/b0_0", "layer": 1, "y": 7, "x": 7, "pixels": 49}]
    key = json.loads((base / "centroids.json").read_text())
    assert key["cell_px"] == 32 and key["min_px"] == 20 and key["labels"] == nl.label_settings(env)
    monkeypatch.setattr(nl, "_cell_centroids", lambda args: pytest.fail("not cached"))
    assert nl.centroids_csv(workers=1) == out
    monkeypatch.undo()
    monkeypatch.setenv("ORX_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(nl, "ProcessPoolExecutor", lambda *a, **k: ThreadPoolExecutor(2))
    changed = make_cfg(sampling={"cell_px": 32, "min_px": 5})
    monkeypatch.setattr(nl, "load_cfg", lambda: changed)
    again = pd.read_csv(nl.centroids_csv(workers=1))
    assert len(again) == 2 and set(again.layer) == {1, 3}  # the 10 px patch counts now


def test_run_labels_blocks_and_writes_tables(env, tmp_path, monkeypatch):
    def fake(row, lab):
        stack = np.zeros((5, 64, 64), np.uint8)
        if row["region"] != "b":
            stack[0, :, :32] = 1  # half of the block is carriageway
            stack[1, 10:12, 8:30] = 1
        stats = {"block": row["block"], "region": row["region"], "surface_pos": int(stack[0].sum())}
        for src in ("bgt", "gdr"):
            stats |= {f"{src}_reliable": False, f"{src}_dx": 0, f"{src}_dy": 0}
            stats |= {f"{src}_ncc": np.nan, f"{src}_ncc0": np.nan}
        return stack, stats

    monkeypatch.setattr(nl, "block_labels", fake)
    monkeypatch.setattr("orx.layer_metrics.ProcessPoolExecutor", lambda *a: ThreadPoolExecutor(2))
    man = nl.run(workers=1)
    assert set(man.region) == {"a", "t"}  # region b has no surface: left out of every split
    assert set(man.split) >= {"train", "test"}
    results = tmp_path / "repo" / "results" / "data_nl"
    blocks = pd.read_csv(results / "blocks.csv")
    assert len(blocks) == 3 * 36 and "settings" not in blocks
    assert {"shifts.csv", "frequencies.csv"} <= {p.name for p in results.iterdir()}
    freq = pd.read_csv(results / "frequencies.csv")
    surf = freq[(freq.kind == "layer") & (freq.name == "surface")].iloc[0]
    assert surf.frequency == pytest.approx(0.5)  # half of the labelled pixels
    assert (tmp_path / "data" / "tb" / "centroids.csv").is_file()
    subset = nl.run(regions=["a"], workers=1)
    assert len(subset) == 36 and "surface_pos" in subset  # a subset returns block statistics


def test_null_gdr_type_is_unsurveyed_not_a_crash():
    # pandas 3 keeps NaN in astype(str), so _types must map a missing type to "".
    df = frame([box(0, 0, 1, 1)] * 2, type=["Doorgetrokken", None])
    specs = [nl.line_spec(t, nl.DEFAULTS) for t in nl._types(df)]
    assert [s["layer"] for s in specs] == [1, None]
