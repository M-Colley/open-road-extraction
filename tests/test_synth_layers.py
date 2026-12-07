"""Tests for orx.data.synth_layers. Scenes use 128 px at 0.32 m so that the scene stays 41 m."""

import json

import cv2
import numpy as np
import pytest
import rasterio

from orx.data import synth_layers as sl

pytestmark = pytest.mark.filterwarnings("ignore::rasterio.errors.NotGeoreferencedWarning")

BASE = {"px": 128, "gsd": 0.32, "seed": 3}


def cfg(**kw):
    return {**BASE, **kw}


def find_seed(kind, start=0, **kw):
    only = {k: (1.0 if k == kind else 0.0) for k in sl.as_dict({})["layout"]}
    c = cfg(layout=only, **kw)
    return c, start


def test_same_seed_identical_bytes():
    a = sl.render_bytes(5, cfg())
    b = sl.render_bytes(5, cfg())
    assert a[0] == b[0] and np.array_equal(a[2], b[2]) and a[3] == b[3]


def test_different_seed_differs():
    a, la, _ = sl.render(1, cfg())
    b, lb, _ = sl.render(2, cfg())
    assert not np.array_equal(a, b)
    assert not np.array_equal(la, lb)


def test_shapes_dtypes_and_decoded_image_matches_file():
    img, lab, params = sl.render(4, cfg())
    data, suffix, lab2, _ = sl.render_bytes(4, cfg())
    assert img.shape == (128, 128, 3) and img.dtype == np.uint8
    assert lab.shape == (5, 128, 128) and lab.dtype == np.uint8 and lab.max() <= 1
    assert suffix == ".jpg" and np.array_equal(lab, lab2)
    dec = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)[..., ::-1]
    assert np.array_equal(img, dec)
    json.dumps(params)
    assert "_bytes" not in params


def test_paint_inside_surface_and_crossing_inside_surface():
    tot = {i: 0 for i in (1, 3, 4)}
    out = {i: 0 for i in (1, 3, 4)}
    for seed in range(14):
        _, lab, _ = sl.render(seed, cfg(wear=False))
        s = lab[0] > 0
        assert (lab[2] > 0)[~s].sum() <= 0.01 * max(lab[2].sum(), 1)
        for i in (1, 3, 4):
            tot[i] += lab[i].sum()
            out[i] += (lab[i] > 0)[~s].sum()
    assert tot[1] > 0
    for i in (1, 3, 4):
        assert out[i] <= 0.01 * max(tot[i], 1)


def test_switches():
    seeds = range(8)
    assert any(sl.render(s, cfg())[2]["vehicles"] for s in seeds)
    for s in seeds:
        p = sl.render(s, cfg(occluders=False))[2]
        assert p["vehicles"] == [] and p["trees"] == [] and p["building_shadow"] is None
        p = sl.render(s, cfg(wear=False))[2]
        assert p["paint"]["base_alpha"] == 1.0 and p["wear"]["fade"] == 1.0
        p = sl.render(s, cfg(textures=False))[2]
        assert p["textures"] == {}
    data, suffix, _lab, p = sl.render_bytes(2, cfg(sensor=False))
    assert suffix == ".png" and p["sensor"] is None
    assert cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR).shape == (128, 128, 3)


def test_switch_leaves_layout_unchanged():
    a = sl.render(7, cfg())[2]
    b = sl.render(7, cfg(occluders=False, wear=False))[2]
    assert a["layout"] == b["layout"] and a["markings"] == b["markings"]


def test_vehicle_removes_line_paint():
    hooked = cfg(wear=False, textures=False, test_hooks={"vehicle_on_line": True})
    free = cfg(wear=False, textures=False, occluders=False)
    checked = 0
    for seed in range(30):
        base = sl.render(seed, free)[1][1].sum()
        if base < 100:
            continue
        lab = sl.render(seed, hooked)[1][1].sum()
        assert lab < base
        checked += 1
        if checked == 2:
            return
    pytest.fail("no scene with line paint found")


@pytest.mark.parametrize("kind", ["straight", "curve", "t_junction", "x_junction", "motorway"])
def test_every_layout_renders(kind):
    c = cfg(layout={k: float(k == kind) for k in sl.as_dict({})["layout"]})
    for seed in range(2):
        _, lab, params = sl.render(seed, c)
        assert params["layout"]["kind"] == kind
        assert lab[0].sum() > 0


def test_junction_has_arm_markings():
    c = cfg(layout={"t_junction": 1.0, "straight": 0, "curve": 0, "x_junction": 0, "motorway": 0})
    seen = set()
    for seed in range(25):
        _, lab, _ = sl.render(seed, c)
        seen |= {i for i in (2, 3, 4) if lab[i].any()}
    assert seen == {2, 3, 4}


def test_generate_manifest_and_skip(tmp_path):
    c = cfg()
    df = sl.generate(tmp_path, 3, c, workers=1)
    assert list(df.columns) == ["id", "image", "mask", "split"] and len(df) == 3
    assert (tmp_path / df["image"][0]).exists()
    with rasterio.open(tmp_path / df["mask"][0]) as src:
        assert src.count == 5 and src.dtypes[0] == "uint8"
        assert list(src.descriptions) == list(sl.LAYERS)
        lab = src.read()
    assert np.array_equal(lab, sl.render(3 * 1_000_003 + 0, c)[1])
    assert len((tmp_path / "params.jsonl").read_text().splitlines()) == 3
    mtime = (tmp_path / df["image"][1]).stat().st_mtime_ns
    sl.generate(tmp_path, 3, c, workers=1)
    assert (tmp_path / df["image"][1]).stat().st_mtime_ns == mtime
    with pytest.raises(ValueError):
        sl.generate(tmp_path, 3, cfg(wear=False), workers=1)
    sl.generate(tmp_path, 3, cfg(wear=False), workers=1, force=True)


def test_generate_process_pool(tmp_path):
    df = sl.generate(tmp_path, 4, cfg(), workers=2)
    assert len(df) == 4 and all((tmp_path / p).exists() for p in df["image"])


def test_background_pool_window_and_render(tmp_path):
    big = np.random.default_rng(0).integers(0, 255, (300, 300, 3), dtype=np.uint8)
    cv2.imwrite(str(tmp_path / "a.png"), big[..., ::-1])
    (tmp_path / "bg.csv").write_text("image,x,y\na.png,10,20\na.png,100,150\n")
    pool = sl.BackgroundPool(tmp_path / "bg.csv", 128)
    win = pool.window(11)
    r = pool.table.iloc[pool.row(11)]
    assert np.array_equal(win, big[r.y : r.y + 128, r.x : r.x + 128])
    assert np.array_equal(pool.window(11), win)
    img, _, p = sl.render(11, cfg(), win)
    assert p["background"] == "image" and img.shape == (128, 128, 3)
    with pytest.raises(ValueError):
        sl.render(11, cfg(), big)


def test_load_synth_cfg_overrides():
    c = sl.load_synth_cfg("default", ["px=256", "wear=false"])
    assert c.px == 256 and c.wear is False and c.supersample == 4


def test_gallery(tmp_path):
    sl.gallery(tmp_path / "g.png", cfg(), n=2)
    assert (tmp_path / "g.png").stat().st_size > 1000
