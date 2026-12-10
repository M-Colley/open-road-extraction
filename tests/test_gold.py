"""Gold test set T1: tile geometry, Label Studio round trip, rasterization, and agreement."""

import json
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import pytest
import shapely

from orx.data import gold

PX = 512


@pytest.fixture(scope="module")
def cfg():
    return gold.load_cfg()


def test_tiles_stay_inside_blocks_and_sheets():
    # Blocks of 1,920 px: a tile with its left column at 0 and top row at 512 fills a corner.
    assert gold.nl_block(0, 512, PX, 1920) == (0, 0)
    assert gold.nl_block(1408, 1920, PX, 1920) == (0, 0)
    assert gold.nl_block(1409, 1920, PX, 1920) is None
    assert gold.nl_block(0, 1921, PX, 1920) is None
    # SWISSIMAGE sheets of 1 km at 8 cm: 12,500 px per sheet.
    assert gold.ch_sheet(12500, 12500 + PX, PX, 0.08, 1000) == (1, 1)
    assert gold.ch_sheet(12499, 12500 + PX, PX, 0.08, 1000) is None
    i, j = gold.tile_index(100.0, 200.0, 0.08, PX)
    assert (i + PX // 2) * 0.08 == pytest.approx(100.0)
    assert (j - PX // 2) * 0.08 == pytest.approx(200.0)


def test_tiles_do_not_overlap():
    taken = gold.Taken(PX)
    taken.add(0, 0)
    assert not taken.free(PX - 1, 0)
    assert taken.free(PX, 0)
    assert taken.free(-PX, PX - 1)
    assert not taken.free(-PX + 1, PX - 1)


def test_second_annotator_counts_follow_the_rules(cfg):
    counts = {"nl": dict(cfg.nl.counts), "ch": dict(cfg.ch.counts)}
    out = gold.second_counts(counts, int(cfg.second))
    assert out == {
        ("nl", "crossing"): 4, ("nl", "signal"): 4, ("nl", "random"): 4,
        ("ch", "crossing"): 2, ("ch", "signal"): 1, ("ch", "random"): 1,
    }  # fmt: skip


def test_node_rules(cfg):
    assert gold.node_rule({"highway": "crossing", "crossing": "zebra"}, cfg) == "crossing"
    assert gold.node_rule({"highway": "crossing", "crossing_ref": "zebra"}, cfg) == "crossing"
    assert gold.node_rule({"highway": "crossing", "crossing:markings": "dots"}, cfg) == "crossing"
    assert gold.node_rule({"highway": "crossing", "crossing": "unmarked"}, cfg) is None
    assert gold.node_rule({"highway": "crossing", "crossing:markings": "no"}, cfg) is None
    assert gold.node_rule({"highway": "give_way"}, cfg) == "signal"
    assert gold.node_rule({"highway": "bus_stop"}, cfg) is None


def test_seeded_order_is_stable():
    keys = [f"t{k}" for k in range(20)]
    assert gold.seeded_order(keys, 0, "a") == gold.seeded_order(list(reversed(keys)), 0, "a")
    assert gold.seeded_order(keys, 0, "a") != gold.seeded_order(keys, 1, "a")


def test_label_config_holds_every_label():
    root = ET.fromstring(gold.label_config())
    values = {lab.get("value") for lab in root.iter("Label")}
    assert values == set(gold.AREA_LABELS) | set(gold.PATH_LABELS)


def scene():
    """Asphalt with a lane line, a stop line, and a symbol, and the shapes that label them."""
    img = np.full((PX, PX, 3), 80, np.uint8)
    img[50:450, 100:102] = 255  # lane line, 2 px wide
    img[300:306, 200:300] = 255  # stop line, 6 px high
    img[410:420, 410:420] = 255  # a symbol
    items = [
        ("surface", "area", shapely.box(10, 10, 500, 500)),
        ("not surface", "area", shapely.box(200, 200, 260, 260)),
        ("crossing", "area", shapely.box(20, 20, 60, 80)),
        ("line", "path", shapely.LineString([(101, 40), (101, 250), (101, 460)])),
        ("stop line", "path", shapely.LineString([(190, 303), (310, 303)])),
        ("other marking", "area", shapely.box(400, 400, 430, 430)),
    ]
    return img, items


def test_label_studio_round_trip(cfg):
    _, items = scene()
    result = [gold.ls_result(k, *item, PX) for k, item in enumerate(items)]
    # Label Studio may list path vertices in any order; prevPointId links restore it.
    result[3]["value"]["vertices"].reverse()
    back = gold.parse_result(result, PX)
    assert [(lab, kind) for lab, kind, _ in back] == [(lab, kind) for lab, kind, _ in items]
    for (_, _, a), (_, _, b) in zip(items, back, strict=True):
        assert a.equals_exact(b, 1e-3) or a.normalize().equals_exact(b.normalize(), 1e-3)


def test_rasterize_tile_layers(cfg):
    img, items = scene()
    stack = gold.rasterize_tile(items, img, cfg)
    assert stack.shape == (5, PX, PX)
    assert (stack[0] == 1).sum() == 490 * 490 - 60 * 60
    assert (stack[2] == 1).sum() == 40 * 60
    line = np.zeros((PX, PX), bool)
    line[50:450, 100:102] = True
    assert np.array_equal(stack[1] == 1, line)
    stop = np.zeros((PX, PX), bool)
    stop[300:306, 200:300] = True
    assert np.array_equal(stack[3] == 1, stop)
    assert (stack[4] == 1).sum() == 0
    # The symbol is no layer: the marking layers are unknown around it, and the surface is known.
    assert (stack[1:, 400:430, 400:430] == gold.IGNORE).all()
    assert (stack[0, 400:430, 400:430] == 1).all()
    assert set(np.unique(stack[1:])) <= {0, 1, gold.IGNORE}


def test_agreement_table():
    a = np.zeros((5, 8, 8), np.uint8)
    a[:, :4] = 1
    b = a.copy()
    t = gold.agreement_table([(a, b)])
    assert np.allclose(t.iou, 1.0) and np.allclose(t.kappa, 1.0)
    b[1, :, :2] = 0  # line: 24 of the 32 positives agree
    b[2] = gold.IGNORE  # crossing: unknown for one annotator
    t = gold.agreement_table([(a, b)]).set_index("layer")
    assert t.at["line", "iou"] == pytest.approx(24 / 32)
    assert t.at["crossing", "pixels"] == 0 and np.isnan(t.at["crossing", "iou"])
    # Cohen's kappa from the 2 x 2 table: p_o = 56/64, p_e = (32*24 + 32*40) / 64**2.
    p_o, p_e = 56 / 64, (32 * 24 + 32 * 40) / 64**2
    assert t.at["line", "kappa"] == pytest.approx((p_o - p_e) / (1 - p_e))


def test_write_manifest_lists_labeled_tiles(cfg, tmp_path, monkeypatch):
    monkeypatch.setenv("ORX_DATA_DIR", str(tmp_path))
    base = gold.root(cfg)
    (base / "labels" / "annotator1").mkdir(parents=True)
    (base / "labels" / "annotator2").mkdir(parents=True)
    tiles = pd.DataFrame(
        {
            "tile": ["nl_0", "nl_1", "ch_0"],
            "country": ["nl", "nl", "ch"],
            "rule": ["crossing", "random", "signal"],
        }
    )
    tiles.to_csv(base / "tiles.csv", index=False)
    for tile in ("nl_0", "ch_0"):
        (base / "labels" / "annotator1" / f"{tile}.tif").touch()
    (base / "labels" / "annotator2" / "nl_1.tif").touch()
    path = gold.write_manifest(cfg, "annotator1")
    assert path == base / "manifest_annotator1.csv"
    out = pd.read_csv(path)
    assert out.columns.tolist() == ["id", "image", "mask", "split", "rule"]
    assert out.to_dict("records") == [
        {
            "id": "nl_0",
            "image": "images/nl_0.tif",
            "mask": "labels/annotator1/nl_0.tif",
            "split": "nl",
            "rule": "crossing",
        },
        {
            "id": "ch_0",
            "image": "images/ch_0.tif",
            "mask": "labels/annotator1/ch_0.tif",
            "split": "ch",
            "rule": "signal",
        },
    ]
    second = pd.read_csv(gold.write_manifest(cfg, "annotator2"))
    assert second["id"].tolist() == ["nl_1"]
    assert b"\r" not in path.read_bytes()


def test_labels_stage_writes_the_vectors(cfg, tmp_path, monkeypatch):
    monkeypatch.setenv("ORX_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(gold, "results_dir", lambda: tmp_path / "results")
    base = gold.root(cfg)
    base.mkdir(parents=True)
    pd.DataFrame(
        {
            "tile": ["nl_0"],
            "country": ["nl"],
            "rule": ["crossing"],
            "crs": ["EPSG:28992"],
            "x0": [90000.0],
            "y1": [450000.0],
        }
    ).to_csv(base / "tiles.csv", index=False)
    img, items = scene()
    gold._write_tif(
        gold.image_path(cfg, "nl_0"), img.transpose(2, 0, 1), "EPSG:28992", 90000.0, 450000.0,
        float(cfg.gsd_m),
    )  # fmt: skip
    result = [gold.ls_result(k, *item, PX) for k, item in enumerate(items)]
    task = {
        "data": {"tile": "nl_0"},
        "annotations": [{"result": result, "updated_at": "2026-01-01T00:00:00Z"}],
    }
    export = tmp_path / "export.json"
    export.write_text(json.dumps([task, {"data": {"tile": "nl_1"}, "annotations": []}]))
    table = gold.labels(cfg, export, "annotator1")
    assert table.tile.tolist() == ["nl_0"]
    path = base / "vectors_annotator1.csv"
    assert b"\r" not in path.read_bytes()
    vec = pd.read_csv(path)
    assert vec.columns.tolist() == ["tile", "label", "kind", "wkt"]
    assert vec.tile.eq("nl_0").all()
    assert [(r.label, r.kind) for r in vec.itertuples()] == [(lab, kind) for lab, kind, _ in items]
    line = shapely.from_wkt(vec[vec.label == "line"].wkt.iloc[0])
    assert line.equals_exact(items[3][2], 1e-2)
    assert (base / "manifest_annotator1.csv").is_file()
