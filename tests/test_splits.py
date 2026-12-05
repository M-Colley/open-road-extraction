import geopandas as gpd
import mercantile
import numpy as np
import pandas as pd
import pytest
import shapely

from orx.data.splits import block_splits, scheme_split, tile_way_counts

FRACTIONS = [0.7, 0.1, 0.2]


@pytest.fixture(autouse=True)
def _env(tmp_path, monkeypatch):
    monkeypatch.setenv("ORX_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("ORX_ROOT", str(tmp_path / "repo"))


def make_index(aois=("a",), blocks=40, per_block=5):
    rows = []
    for aoi in aois:
        for b in range(blocks):
            for _ in range(per_block):
                rows.append({"aoi": aoi, "tile_x": 100 + b % 8, "tile_y": 200 + b // 8})
    df = pd.DataFrame(rows)
    df["id"] = [f"c{i}" for i in range(len(df))]
    return df


def test_block_splits_keep_blocks_together():
    idx = make_index(aois=("a", "b"))
    out = block_splits(idx, 0, FRACTIONS)
    assert set(out) <= {"train", "val", "test"}
    per_block = out.groupby([idx["aoi"], idx["tile_x"], idx["tile_y"]]).nunique()
    assert (per_block == 1).all()


def test_block_splits_fractions():
    idx = make_index(blocks=100, per_block=4)
    frac = block_splits(idx, 0, FRACTIONS).value_counts(normalize=True)
    assert frac["train"] == pytest.approx(0.7, abs=0.08)
    assert frac["val"] == pytest.approx(0.1, abs=0.06)
    assert frac["test"] == pytest.approx(0.2, abs=0.08)


def test_block_splits_seed():
    idx = make_index()
    a = block_splits(idx, 0, FRACTIONS)
    assert a.equals(block_splits(idx, 0, FRACTIONS))
    assert not a.equals(block_splits(idx, 1, FRACTIONS))


def test_scheme_split():
    chips = pd.DataFrame(
        {
            "aoi": ["a", "a", "a", "b", "b", "b", "c", "c"],
            "split": ["train", "val", "test", "train", "val", "test", "test", "train"],
        }
    )
    assert scheme_split(chips, "block").equals(chips["split"])
    loco = scheme_split(chips, "loco_b")
    assert loco.tolist() == ["train", "val", "train", "test", "test", "test", "train", "train"]
    for aoi in ("a", "c"):
        assert "test" not in set(loco[chips["aoi"] == aoi])
    with pytest.raises(ValueError, match="unknown AOI"):
        scheme_split(chips, "loco_zzz")
    with pytest.raises(ValueError, match="unknown split scheme"):
        scheme_split(chips, "random")


def test_tile_way_counts():
    zoom, x, y = 15, 5000, 12000
    box = {k: shapely.box(*mercantile.bounds(x + k, y, zoom)) for k in (0, 1)}
    c0, c1 = box[0].centroid, box[1].centroid
    crossing = shapely.LineString([c0, c1])
    inside = shapely.LineString([(c0.x, c0.y), (c0.x + 1e-4, c0.y + 1e-4)])
    roads = gpd.GeoDataFrame(
        {"osmid": [1, 2, 2], "geometry": [crossing, inside, inside]}, crs="EPSG:4326"
    )
    index = pd.DataFrame(
        {
            "tile_x": [x, x, x + 1, x + 5],
            "tile_y": [y, y, y, y],
        },
        index=[10, 11, 12, 13],
    )
    out = tile_way_counts(index, roads, zoom)
    assert out.index.tolist() == [10, 11, 12, 13]
    assert out.tolist() == [2, 2, 1, 0]
    assert np.issubdtype(out.dtype, np.integer)


def test_filter_flags_and_counts():
    from omegaconf import OmegaConf

    from orx.data.splits import chip_counts, filter_flags

    cfg = OmegaConf.create(
        {"tile_filter": {"snapshot": "now", "min_ways": 25}, "min_valid_frac": 0.25}
    )
    chips = pd.DataFrame(
        {
            "aoi": ["a", "a", "a", "b"],
            "split": ["train", "train", "test", "test"],
            "n_ways_now": [30, 10, 25, 40],
            "valid_frac": [0.9, 0.9, 0.2, None],
            "has_human": [True, False, True, True],
        }
    )
    flagged = filter_flags(chips, cfg)
    assert flagged["pass_tile_filter"].tolist() == [True, False, True, True]
    assert flagged["pass_valid"].tolist() == [True, True, False, False]
    counts = chip_counts(flagged).set_index(["aoi", "split"])
    assert counts.loc[("a", "train")].to_dict() == {
        "chips": 2,
        "has_human": 1,
        "pass_valid": 2,
        "pass_tile_filter": 1,
        "train_ready": 1,
        "eval_ready": 1,
    }
    assert counts.loc[("a", "test"), "eval_ready"] == 0
    assert counts.loc[("b", "test"), "chips"] == 1


def test_filter_flags_without_valid_frac():
    from omegaconf import OmegaConf

    from orx.data.splits import filter_flags

    cfg = OmegaConf.create(
        {"tile_filter": {"snapshot": "date", "min_ways": 1}, "min_valid_frac": 0.0}
    )
    flagged = filter_flags(pd.DataFrame({"n_ways_date": [0, 1]}), cfg)
    assert flagged["pass_tile_filter"].tolist() == [False, True]
    assert not flagged["pass_valid"].any()
