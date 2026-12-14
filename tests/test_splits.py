import shutil
from pathlib import Path

import geopandas as gpd
import mercantile
import numpy as np
import pandas as pd
import pytest
import shapely

from orx.config import load_data_config
from orx.data.splits import (
    MANIFEST_COLUMNS,
    block_splits,
    scheme_split,
    subset_train,
    tile_way_counts,
    track_a_manifest,
)
from orx.paths import results_dir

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


@pytest.fixture
def configs(tmp_path):
    shutil.copytree(Path(__file__).resolve().parents[1] / "configs", tmp_path / "repo" / "configs")


CHIP_ROWS = [
    # id, aoi, split, has_human, valid_frac, n_ways_now
    ("v0", "vegas", "train", True, 0.9, 30),
    ("v1", "vegas", "train", True, 0.9, 10),
    ("v2", "vegas", "train", False, 0.9, 30),
    ("v3", "vegas", "train", True, 0.1, 30),
    ("v4", "vegas", "val", True, 0.9, 1),
    ("v5", "vegas", "val", False, 0.9, 30),
    ("v6", "vegas", "test", True, 0.9, 5),
    ("p0", "paris", "train", True, 0.9, 30),
    ("p1", "paris", "test", True, 0.9, 5),
    ("p2", "paris", "test", False, 0.9, 30),
    ("p3", "paris", "val", True, 0.9, 30),
    ("s0", "shanghai", "train", True, 0.9, 30),
]


def make_chips():
    df = pd.DataFrame(
        CHIP_ROWS, columns=["id", "aoi", "split", "has_human", "valid_frac", "n_ways_now"]
    )
    df["tile_x"], df["tile_y"] = np.arange(len(df)), 0
    df["n_ways_date"] = df["n_ways_now"]
    return df[
        [
            "id",
            "aoi",
            "tile_x",
            "tile_y",
            "split",
            "has_human",
            "valid_frac",
            "n_ways_now",
            "n_ways_date",
        ]
    ]


def manifest(*overrides):
    data = load_data_config("spacenet", [f"data.{o}" for o in overrides])
    return track_a_manifest(data, make_chips()), data


def rows_of(m):
    return {r.id: (r.split, r["mask"]) for _, r in m.iterrows()}


@pytest.mark.usefixtures("configs")
def test_track_a_manifest_block_osm():
    m, _ = manifest()
    assert list(m.columns) == MANIFEST_COLUMNS
    rows = rows_of(m)
    # v1 fails the tile filter, v2 has an OSM tile but the filter does not need human labels,
    # v3 has no valid imagery, v5 has no human label, p2 has no human label
    assert set(rows) == {"v0", "v2", "v4", "v6", "p0", "p1", "p3", "s0"}
    assert rows["v0"] == ("train", "labels/osm_now_fixed/v0.tif")
    assert rows["v2"] == ("train", "labels/osm_now_fixed/v2.tif")
    assert rows["v4"] == ("val", "labels/human_fixed/v4.tif")
    assert rows["v6"] == ("test", "labels/human_fixed/v6.tif")
    assert (m["image"] == "images/" + m["id"] + ".tif").all()


@pytest.mark.usefixtures("configs")
def test_track_a_manifest_human_labels():
    m, _ = manifest("label_train=human_fixed")
    rows = rows_of(m)
    # train rows need has_human instead of the tile filter
    assert set(rows) == {"v0", "v1", "v4", "v6", "p0", "p1", "p3", "s0"}
    assert rows["v1"] == ("train", "labels/human_fixed/v1.tif")


@pytest.mark.usefixtures("configs")
def test_track_a_manifest_human_labels_with_tile_filter():
    # E-A7: human labels on the training chips that also pass the tile filter
    m, _ = manifest("label_train=human_fixed", "tile_filter.human=true")
    rows = rows_of(m)
    assert set(rows) == {"v0", "v4", "v6", "p0", "p1", "p3", "s0"}
    assert rows["v0"] == ("train", "labels/human_fixed/v0.tif")
    assert rows["v4"] == ("val", "labels/human_fixed/v4.tif")


@pytest.mark.usefixtures("configs")
def test_track_a_manifest_pseudo_labels_keep_the_tile_filter():
    # M5 targets exist for the training chips of the OSM teacher, so the student keeps them
    osm, _ = manifest()
    m, _ = manifest("label_train=pseudo_p3_b0_seed0")
    rows = rows_of(m)
    assert set(rows) == set(rows_of(osm))
    assert rows["v2"] == ("train", "labels/pseudo_p3_b0_seed0/v2.tif")
    assert "v1" not in rows
    assert rows["v4"] == ("val", "labels/human_fixed/v4.tif")


@pytest.mark.usefixtures("configs")
def test_track_a_manifest_loco():
    m, _ = manifest("split.scheme=loco_vegas")
    rows = rows_of(m)
    assert set(rows) == {"v0", "v1", "v4", "v6", "p0", "p2", "p3", "s0"}
    for i in ("v0", "v1", "v4", "v6"):
        assert rows[i] == ("test", f"labels/human_fixed/{i}.tif")
    # paris test blocks become train, which needs the tile filter and no human label
    assert rows["p2"] == ("train", "labels/osm_now_fixed/p2.tif")
    assert "p1" not in rows
    assert rows["p3"][0] == "val"
    assert (m[m["aoi"] == "vegas"]["split"] == "test").all()
    assert "test" not in set(m[m["aoi"] != "vegas"]["split"])


@pytest.mark.usefixtures("configs")
def test_track_a_manifest_aois():
    m, _ = manifest("aois=[vegas]")
    assert set(m["aoi"]) == {"vegas"}
    assert set(m["id"]) == {"v0", "v2", "v4", "v6"}


@pytest.mark.usefixtures("configs")
def test_track_a_manifest_min_ways_override():
    low, _ = manifest("tile_filter.min_ways=5")
    assert {"v1"} <= set(rows_of(low))
    high, _ = manifest("tile_filter.min_ways=100")
    assert "train" not in set(high["split"])
    assert set(high["split"]) == {"val", "test"}


@pytest.mark.usefixtures("configs")
def test_track_a_manifest_reads_chips_csv(tmp_path):
    out = results_dir() / "data"
    out.mkdir(parents=True)
    make_chips().to_csv(out / "chips.csv", index=False)
    data = load_data_config("spacenet")
    assert track_a_manifest(data).equals(track_a_manifest(data, make_chips()))


def _train_rows(seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for aoi in ("a", "b"):
        for x in range(20):
            rows += [(f"{aoi}{x}_{j}", aoi, x, 0, "train") for j in range(int(rng.integers(1, 6)))]
        for s in ("val", "test"):
            rows += [(f"{aoi}_{s}{i}", aoi, 100 + i, 0, s) for i in range(3)]
    return pd.DataFrame(rows, columns=["id", "aoi", "tile_x", "tile_y", "split"])


def _kept(rows, keep):
    return set(rows.loc[keep & (rows["split"] == "train"), "id"])


def _selected(rows, keep, aoi):
    return rows[keep & (rows["aoi"] == aoi) & (rows["split"] == "train")]


def test_subset_train_keeps_non_train_rows():
    rows = _train_rows()
    n_train = (rows["split"] == "train").sum()
    for unit in ("blocks", "chips"):
        keep = subset_train(rows, 0.1, unit)
        assert keep[rows["split"] != "train"].all()
        assert 0 < keep[rows["split"] == "train"].sum() < n_train


def test_subset_train_blocks_count():
    import math

    rows = _train_rows()
    for f in (0.1, 0.3, 0.55):
        keep = subset_train(rows, f, "blocks")
        for aoi in ("a", "b"):
            assert _selected(rows, keep, aoi)["tile_x"].nunique() == math.ceil(f * 20)


def test_subset_train_chips_prefix():
    rows = _train_rows()
    sizes = {"a": [], "b": []}
    for f in (0.001, 0.1, 0.3, 0.6, 1.0):
        keep = subset_train(rows, f, "chips")
        for aoi in ("a", "b"):
            sel = _selected(rows, keep, aoi)
            total = ((rows["aoi"] == aoi) & (rows["split"] == "train")).sum()
            assert sel["tile_x"].nunique() >= 1
            assert len(sel) >= f * total
            sizes[aoi].append(len(sel))
    for aoi in sizes:
        assert sizes[aoi] == sorted(sizes[aoi])
        assert sizes[aoi][-1] == ((rows["aoi"] == aoi) & (rows["split"] == "train")).sum()


def test_subset_train_nesting_and_seed():
    rows = _train_rows()
    for unit in ("blocks", "chips"):
        small, large = subset_train(rows, 0.1, unit), subset_train(rows, 0.3, unit)
        assert _kept(rows, small) < _kept(rows, large)
        assert _kept(rows, subset_train(rows, 0.3, unit, seed=1)) != _kept(rows, large)


def test_subset_train_unknown_unit():
    with pytest.raises(ValueError, match="unit"):
        subset_train(_train_rows(), 0.5, "pixels")


class _Sentinel(Exception):
    pass


def _write_outputs(out, aois=("a", "b"), processed=False):
    from orx.data.splits import _outputs

    out.mkdir(parents=True, exist_ok=True)
    files = _outputs(out, processed)
    pd.DataFrame({"aoi": list(aois)}).to_csv(files[0], index=False)
    for f in files[1:]:
        f.write_text("x")
    return files


def test_outputs_lists_chip_table_first():
    from orx.data.splits import _outputs

    out = Path("o")
    short = _outputs(out, False)
    assert len(short) == 2
    assert short[0] == out / "chips.csv"
    full = _outputs(out, True)
    assert len(full) == 6
    assert full[0] == out / "chips.csv"


def test_cached_missing_output(tmp_path):
    from orx.data.splits import _cached

    files = _write_outputs(tmp_path / "out")
    assert _cached(files, tmp_path / "p.parquet", ["a", "b"]) is not None
    files[1].unlink()
    assert _cached(files, tmp_path / "p.parquet", ["a", "b"]) is None


def test_cached_processed_newer_than_chips(tmp_path):
    import os

    from orx.data.splits import _cached

    files = _write_outputs(tmp_path / "out")
    processed = tmp_path / "p.parquet"
    processed.write_text("x")
    os.utime(files[0], (1_700_000_000,) * 2)
    os.utime(processed, (1_700_000_100,) * 2)
    assert _cached(files, processed, ["a", "b"]) is None
    os.utime(processed, (1_699_999_900,) * 2)
    cached = _cached(files, processed, ["a", "b"])
    assert cached is not None
    assert list(cached["aoi"]) == ["a", "b"]


def test_cached_aoi_mismatch(tmp_path):
    from orx.data.splits import _cached

    files = _write_outputs(tmp_path / "out")
    processed = tmp_path / "p.parquet"
    assert _cached(files, processed, ["a", "c"]) is None
    assert _cached(files, processed, ["a"]) is None
    assert isinstance(_cached(files, processed, ["b", "a"]), pd.DataFrame)


@pytest.fixture
def run_env(monkeypatch):
    from omegaconf import OmegaConf

    import orx.data.splits as splits

    cfg = OmegaConf.create({"root": "spacenet", "aois": ["a", "b"], "tile_filter": {"zoom": 15}})
    monkeypatch.setattr(splits, "load_data_config", lambda *_a, **_k: cfg)

    def fail(*_a, **_k):
        raise _Sentinel

    monkeypatch.setattr(splits, "chip_index", fail)
    return splits


def test_run_returns_cached_table(run_env):
    _write_outputs(results_dir() / "data")
    chips = run_env.run()
    assert list(chips["aoi"]) == ["a", "b"]


def test_run_force_recomputes(run_env):
    _write_outputs(results_dir() / "data")
    with pytest.raises(_Sentinel):
        run_env.run(force=True)
