"""Tests for the pure helpers of orx.data.nl_labels."""

import numpy as np
import pandas as pd
import pytest
import rasterio
from omegaconf import OmegaConf

from orx.data import nl_labels as nl

CFG = nl.DEFAULTS


@pytest.mark.parametrize(
    ("text", "layer", "width"),
    [
        ("Onond. 15 cm.", 1, 0.15),
        ("Onond 20 cm.", 1, 0.20),
        ("3 - 9 15 cm.", 1, 0.15),
        ("1 - 3 10 cm.", 1, 0.10),
        ("Doorgetrokken", 1, 0.15),
        ("Onderbroken", 1, 0.15),
        ("Blokstreep 0,45/1,00 m.", 1, 0.45),
        ("Blokstreep", 1, 0.30),
        ("Stopstreep 30/20 cm.", 3, 0.30),
        ("Stopstreep", 3, 0.30),
        ("Driehoeksmarkering 0,50/0,70 m.", 3, 1.4),
        ("Driehoeksmarkering", 3, 1.4),
        ("Calibratiestreep", None, 1.0),
        ("", None, 1.0),
        (None, None, 1.0),
    ],
)
def test_line_spec(text, layer, width):
    spec = nl.line_spec(text, CFG)
    assert spec["layer"] == layer
    assert spec["width"] == pytest.approx(width)


def test_line_spec_uses_default_width():
    assert nl.line_spec("Doorgetrokken", {**CFG, "default_width_m": 0.2})["width"] == 0.2


@pytest.mark.parametrize(
    ("text", "want"),
    [
        ("Voetgangersoversteekplaats", 2),
        ("Oversteekplaats voor fietsers", 2),
        ("F.O.P.", 2),
        ("Haaientanden", None),
        ("", None),
        (None, None),
    ],
)
def test_area_spec(text, want):
    assert nl.area_spec(text) == want


def test_point_spec_arrows():
    spec = nl.point_spec("Pijl rechtsaf 7,5 m.", CFG)
    assert spec == {"kind": "arrow", "length": 7.5, "width": CFG["arrow_width_m"]["turn"]}
    straight = nl.point_spec("Pijl rechtdoor 5,0 m.", CFG)
    assert straight["width"] == CFG["arrow_width_m"]["straight"] and straight["length"] == 5.0
    ghost = nl.point_spec("Spookpijl links 4,0 m.", CFG)
    assert ghost["kind"] == "arrow" and ghost["width"] == CFG["arrow_width_m"]["straight"]
    assert nl.point_spec("Voorsorteerpijl", CFG)["length"] == 5.0  # no length: 5 m default
    assert nl.point_spec("Voorwaarschuwingsdriehoek 6,0 m.", CFG)["kind"] == "arrow"


def test_point_spec_skip_and_symbols():
    assert nl.point_spec("Wegdekreflector", CFG) is None
    assert nl.point_spec("Wegdekreflector (blauw)", CFG) is None
    assert nl.point_spec("Fietssymbool", CFG) == {"kind": "symbol", "radius": 2.0}
    assert nl.point_spec("Symbool (6 m)", CFG)["radius"] == pytest.approx(3.5)
    assert nl.point_spec("Symbool (1,0 m)", CFG)["radius"] == 2.0
    assert nl.point_spec(None, CFG)["kind"] == "symbol"


def test_arrow_box_east():
    box = nl.arrow_box(10.0, 20.0, 90.0, 4.0, 2.0)  # bearing 90 is east
    x0, y0, x1, y1 = box.bounds
    assert (x0, x1) == pytest.approx((9.5, 14.5))  # tail at x=10, 0.5 m padding each end
    assert (y0, y1) == pytest.approx((19.0, 21.0))
    assert box.area == pytest.approx(5.0 * 2.0)


def test_arrow_box_north_and_south():
    north = nl.arrow_box(0.0, 0.0, 0.0, 4.0, 2.0)
    assert north.bounds == pytest.approx((-1.0, -0.5, 1.0, 4.5))
    south = nl.arrow_box(0.0, 0.0, 180.0, 4.0, 2.0)
    assert south.bounds == pytest.approx((-1.0, -4.5, 1.0, 0.5))
    west = nl.arrow_box(0.0, 0.0, 270.0, 4.0, 2.0)
    assert west.bounds == pytest.approx((-4.5, -1.0, 0.5, 1.0))


def test_built_after_dates():
    ms = lambda d: pd.Timestamp(d).value // 10**6  # noqa: E731
    df = pd.DataFrame(
        {
            "datumaanleg": [
                ms("2020-01-01"),
                ms("2026-06-01"),
                ms("2026-04-30"),  # equal to the cut-off: not later
                183251289600000,  # 7777-01-01 placeholder: unknown
                -2209161600000,  # 1899-12-30 placeholder: not later
                None,
            ]
        }
    )
    assert nl._built_after(df, "2026-04-30").tolist() == [False, True, False, False, False, False]
    assert ms("2100-01-01") < 183251289600000  # the placeholder is a valid, far future date


def test_built_after_without_column_or_rows():
    assert nl._built_after(pd.DataFrame({"x": [1, 2]}), "2026-04-30").tolist() == [False, False]
    assert len(nl._built_after(pd.DataFrame({"datumaanleg": []}), "2026-04-30")) == 0
    strings = pd.DataFrame({"datumaanleg": ["abc", None]})
    assert nl._built_after(strings, "2026-04-30").tolist() == [False, False]


def split_cfg(val_frac=0.25, group=3, seed=0):
    return OmegaConf.create(
        {
            "split": {"val_frac": val_frac, "group_blocks": group, "seed": seed},
            "regions": {"a": {"split": "train"}, "b": {"split": "train"}, "t": {"split": "test"}},
        }
    )


def grid_blocks():
    rows = [
        {"region": r, "bx": x - 5, "by": y + 2}
        for r in ("a", "b", "t")
        for x in range(6)
        for y in range(6)
    ]
    return pd.DataFrame(rows)


def test_split_blocks_groups_and_regions():
    blocks = grid_blocks()
    s = nl.split_blocks(blocks, split_cfg())
    assert set(s) == {"train", "val", "test"}
    assert (s[blocks.region == "t"] == "test").all()
    for r in ("a", "b"):
        rows = blocks[blocks.region == r]
        sub = s[rows.index]
        assert (sub == "val").sum() == 9  # 1 of 4 groups of 3 x 3 blocks
        gx = (rows.bx - rows.bx.min()) // 3
        gy = (rows.by - rows.by.min()) // 3
        for _, idx in rows.groupby([gx, gy]).groups.items():
            assert sub[idx].nunique() == 1  # a group is never split across val and train
    assert nl.split_blocks(blocks, split_cfg()).equals(s)  # deterministic
    assert len(nl.split_blocks(blocks, split_cfg(seed=1))) == len(blocks)


def test_split_blocks_extremes():
    blocks = grid_blocks()
    none = nl.split_blocks(blocks, split_cfg(val_frac=0.0))
    assert "val" not in set(none)
    everything = nl.split_blocks(blocks, split_cfg(val_frac=1.0))
    assert (everything[blocks.region != "t"] == "val").all()


def stats_table(gdr_reliable=False):
    rows = []
    for x in range(3):
        for y in range(3):
            centre = (x, y) == (1, 1)
            rows.append(
                {
                    "region": "r",
                    "block": f"b{x}_{y}",
                    "bgt_reliable": True,
                    "bgt_dx": 6 if centre else 2,
                    "bgt_dy": 0,
                    "bgt_ncc": 0.9,
                    "bgt_ncc0": 0.5,
                    "gdr_reliable": gdr_reliable,
                    "gdr_dx": 1,
                    "gdr_dy": 1,
                    "gdr_ncc": 0.8 if gdr_reliable else np.nan,
                    "gdr_ncc0": 0.4 if gdr_reliable else np.nan,
                }
            )
    return pd.DataFrame(rows)


def test_shift_summary():
    gsd = 0.08
    out = nl.shift_summary(stats_table(), gsd).set_index(["source", "region"])
    assert len(out) == 4  # bgt and gdr, region r and all
    b = out.loc[("bgt", "r")]
    assert b.estimated == 9 and b.reliable == 9 and b.with_neighbours == 9
    assert b.median_dx_m == pytest.approx(2 * gsd) and b.median_dy_m == 0
    assert b.size_median_m == pytest.approx(2 * gsd)
    assert b.size_p90_m == pytest.approx(2.8 * gsd)
    assert b.ncc0_median == pytest.approx(0.5) and b.ncc_gain_median == pytest.approx(0.4)
    assert b.neighbour_dev_median_m == pytest.approx(0.0)
    assert out.loc[("bgt", "all")].reliable == 9


def test_shift_summary_without_reliable_blocks():
    out = nl.shift_summary(stats_table(gdr_reliable=False), 0.08).set_index(["source", "region"])
    g = out.loc[("gdr", "r")]
    assert g.estimated == 0 and g.reliable == 0 and g.with_neighbours == 0
    assert np.isnan(g.median_dx_m) and np.isnan(g.size_median_m)
    assert np.isnan(g.neighbour_dev_median_m)


@pytest.mark.filterwarnings("ignore::rasterio.errors.NotGeoreferencedWarning")
def test_cell_centroids(tmp_path):
    t = np.zeros((5, 64, 64), np.uint8)
    t[0] = 1  # surface is not a marking layer
    t[1, 4:11, 4:11] = 1  # 49 px in cell (0, 0)
    t[2, 28:36, 4:12] = 1  # 32 px in cells (0, 0) and (1, 0) each
    t[3, 50:52, 50:55] = 1  # 10 px: under min_px
    t[4, 40:50, 40:50] = 255  # unlabelled is not positive
    path = tmp_path / "b.tif"
    with rasterio.open(
        path, "w", driver="GTiff", height=64, width=64, count=5, dtype="uint8"
    ) as dst:
        dst.write(t)
    out = nl._cell_centroids((str(path), "r/b", 32, 20))
    assert sorted(out) == sorted(
        [("r/b", 1, 7, 7, 49), ("r/b", 2, 30, 8, 32), ("r/b", 2, 34, 8, 32)]
    )
    assert nl._cell_centroids((str(path), "r/b", 32, 60)) == []
    assert {k for _, k, *_ in nl._cell_centroids((str(path), "r/b", 64, 5))} == {1, 2, 3}
