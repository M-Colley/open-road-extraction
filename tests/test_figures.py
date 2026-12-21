"""Tests for report figures."""

from __future__ import annotations

import numpy as np
import pandas as pd
import rasterio

from orx.figures import chip_grid, failure_chips, metric_bars, profile_lines, quantile_chips


def _arms() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "arm": ["a", "b", "c", "a"],
            "target": ["test", "test", "test", "val"],
            "chip_iou": [0.5, 0.6, np.nan, 0.4],
            "chip_iou_low": [0.4, 0.5, np.nan, 0.3],
            "chip_iou_high": [0.6, 0.7, np.nan, 0.5],
            "chip_apls": [0.3, 0.4, 0.5, 0.2],
            "chip_apls_low": [np.nan, 0.3, 0.4, 0.1],
            "chip_apls_high": [np.nan, 0.5, 0.6, 0.3],
        }
    )


def test_metric_bars(tmp_path):
    out = metric_bars(_arms(), tmp_path / "sub" / "bars.png", reference="a")
    first = [f.read_bytes() for f in (out, out.with_suffix(".pdf"))]
    metric_bars(_arms(), out, reference="a")
    assert [f.read_bytes() for f in (out, out.with_suffix(".pdf"))] == first  # no timestamp


def test_profile_lines(tmp_path):
    base = pd.DataFrame({"distance_px": [0, 1, 2], "share": [0.4, 0.2, 0.0]})
    parts = [
        base.assign(target=t, source=s, seed=pd.array([seed] * 3, "Int64"))
        for t in ("vegas_w12", "paris_w12")
        for s, seed in (("control", pd.NA), ("training", pd.NA), ("bce", 0), ("bce", 1))
    ]
    out = profile_lines(pd.concat(parts, ignore_index=True), tmp_path / "sub" / "profiles.png")
    assert out.stat().st_size > 0
    assert out.with_suffix(".pdf").stat().st_size > 0


def test_quantile_chips():
    s = pd.Series([3, 1, np.nan, 2, 2, 5, 4, 0], index=list("abcdefgh"))
    # sorted valid ids: h(0) b(1) d(2) e(2) a(3) g(4) f(5); positions for n=3: 1, 3, 5
    assert quantile_chips(s, n=3) == ["b", "e", "g"]
    assert quantile_chips(s, n=10) == ["h", "b", "d", "e", "a", "g", "f"]


def test_failure_chips():
    v = pd.Series([0.1, 0.1, 0.1, 0.0, np.nan, 0.5], index=["a", "b", "c", "d", "e", "f"])
    length = pd.Series({"a": 5.0, "b": 9.0, "c": 9.0})
    assert failure_chips(v, n=4, length=length) == ["d", "b", "c", "a"]
    assert failure_chips(v, n=3) == ["d", "a", "b"]


def _write(path, arr):
    path.parent.mkdir(parents=True, exist_ok=True)
    count = arr.shape[0]
    with rasterio.open(
        path, "w", driver="GTiff", height=32, width=32, count=count, dtype="uint8"
    ) as dst:
        dst.write(arr)


def test_chip_grid(tmp_path):
    rng = np.random.default_rng(0)
    ids = ["AOI_1_a", "AOI_1_b"]
    for cid in ids:
        _write(tmp_path / "images" / f"{cid}.tif", rng.integers(0, 255, (3, 32, 32), np.uint8))
        lab = np.zeros((1, 32, 32), np.uint8)
        lab[0, 10:12, :] = 1
        lab[0, :, :3] = 255
        _write(tmp_path / "labels" / "human_fixed" / f"{cid}.tif", lab)
    prob = np.zeros((32, 32), np.uint8)
    prob[:, 15:17] = 255
    np.savez_compressed(tmp_path / "m1.npz", **{ids[0]: prob})
    np.savez_compressed(tmp_path / "m2.npz", **{ids[0]: prob, ids[1]: prob})
    out = chip_grid(
        ids,
        tmp_path,
        [("M1", tmp_path / "m1.npz"), ("M2", tmp_path / "m2.npz")],
        tmp_path / "o" / "grid.jpg",
        notes={ids[0]: {"M1": "IoU 0.5"}},
    )
    assert out.stat().st_size > 0
