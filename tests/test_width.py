"""Tests of the local width measurement of predicted roads (`orx.width`)."""

from __future__ import annotations

import json
import pickle

import numpy as np
import pandas as pd
import pytest
import rasterio
import shapely
from omegaconf import OmegaConf
from rasterio.transform import from_origin
from shapely.geometry import LineString

from orx import width

ROWS, COLS, GSD = 120, 200, 0.6
X0, Y0 = 500000.0, 4000000.0
ROW_A, ROW_B, ROW_MID = 30, 90, 60
MAX_DIST_PX = 5 / GSD


def _band(arr: np.ndarray, centre: int, half: int, value: int) -> None:
    arr[centre - half : centre + half + 1] = value


def make_chip(folder, cid: str, label_ignore_cols: int = 0, with_lines: bool = True) -> dict:
    """Write a label GeoTIFF and a probability `.npz`, and return the task dict of `measure`."""
    label = np.zeros((ROWS, COLS), np.uint8)
    _band(label, ROW_A, 2, 1)
    _band(label, ROW_B, 2, 1)
    label[:, :label_ignore_cols] = 255
    path = folder / f"{cid}.tif"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=ROWS,
        width=COLS,
        count=1,
        dtype="uint8",
        crs="EPSG:32611",
        transform=from_origin(X0, Y0, GSD, GSD),
    ) as dst:
        dst.write(label, 1)
    prob = np.zeros((ROWS, COLS), np.uint8)
    _band(prob, ROW_A, 4, 255)
    _band(prob, ROW_B, 7, 200)
    _band(prob, ROW_B, 3, 255)
    _band(prob, ROW_MID, 3, 255)
    probs = folder / f"probs_{cid}.npz"
    np.savez(probs, **{cid: prob})
    lines = [
        LineString([(X0, Y0 - (r + 0.5) * GSD), (X0 + COLS * GSD, Y0 - (r + 0.5) * GSD)])
        for r in (ROW_A, ROW_B)
    ]
    wkb = np.array([shapely.to_wkb(g) for g in lines], dtype=object)
    empty = np.empty(0, dtype=object)
    return {
        "id": cid,
        "probs": str(probs),
        "label": str(path),
        "ignore": 255,
        "bins": [1, 2, 3],
        "thresholds": [0.5, 0.7, 0.9],
        "max_dist_px": MAX_DIST_PX,
        "lines": wkb if with_lines else empty,
        "lanes": np.array([1, 3]) if with_lines else np.empty(0, dtype=int),
    }


def test_lane_codes():
    got = width.lane_codes([-1, 0, 1, 2, 3, 7], [1, 2, 3])
    assert got.tolist() == [255, 255, 1, 2, 3, 3]
    got = width.lane_codes([1, 2, 3, 4, 9], [1, 2, 4])
    assert got.tolist() == [1, 2, 2, 3, 3]


def test_bin_names():
    assert width.bin_names([1, 2, 3]) == ["1", "2", "3 or more"]
    assert width.bin_names([1, 2, 4]) == ["1", "2 to 3", "4 or more"]


def test_chip_width_bins(tmp_path):
    r = width.chip_width(make_chip(tmp_path, "c1"))
    w = r["widths"]
    for b, expected in ((0, 5), (2, 5)):
        assert np.median(w["label", None, b]) == pytest.approx(expected)
    assert np.median(w["prediction", 0.5, 0]) == pytest.approx(9)
    assert np.median(w["prediction", 0.5, 2]) == pytest.approx(15)
    assert np.median(w["prediction", 0.9, 0]) == pytest.approx(9)
    assert np.median(w["prediction", 0.9, 2]) == pytest.approx(7)
    assert len(w["prediction", 0.5, 1]) == 0
    for key in (("label", None), ("prediction", 0.5), ("prediction", 0.9)):
        assert len(w[(*key, "all")]) == len(w[(*key, 0)]) + len(w[(*key, 2)])
    assert r["skeleton"]["prediction", 0.5] > len(w["prediction", 0.5, "all"])


def test_chip_width_ignore(tmp_path):
    base = width.chip_width(make_chip(tmp_path, "c1"))
    cut = width.chip_width(make_chip(tmp_path, "c1", label_ignore_cols=100))
    assert cut["skeleton"]["prediction", 0.5] < base["skeleton"]["prediction", 0.5]
    assert len(cut["widths"]["prediction", 0.5, "all"]) < len(
        base["widths"]["prediction", 0.5, "all"]
    )


def test_chip_width_no_lines(tmp_path):
    r = width.chip_width(make_chip(tmp_path, "c1", with_lines=False))
    for key, w in r["widths"].items():
        assert len(w) == 0, key
    assert r["skeleton"]["prediction", 0.5] > 0


def test_summarize_pickle(tmp_path):
    results = [
        pickle.loads(pickle.dumps(width.chip_width(make_chip(tmp_path, cid))))
        for cid in ("c1", "c2")
    ]
    df = width.summarize(results, [1, 2, 3], "t")
    assert not df.duplicated(["source", "threshold", "lanes"]).any()
    assert len(df) == 4 * (1 + 3)
    label = df[df["source"] == "label"]
    assert len(label) == 4
    assert label["threshold"].isna().all()
    assert df[df["source"] == "prediction"]["threshold"].notna().all()
    assert set(df["lanes"]) == {"1", "2", "3 or more", "all"}
    names = {0: "1", 1: "2", 2: "3 or more", "all": "all"}
    for _, row in df.iterrows():
        t = None if row["source"] == "label" else row["threshold"]
        b = next(k for k, v in names.items() if v == row["lanes"])
        assert row["pixels"] == sum(len(r["widths"][row["source"], t, b]) for r in results)


def _measure_setup(tmp_path, monkeypatch, ids=("c1", "c2"), npz_ids=None):
    from orx import config, evaluate, train
    from orx.data import dataset

    run = tmp_path / "run"
    run.mkdir(parents=True)
    data = tmp_path / "data"
    labels = data / "labels" / "human_fixed"
    labels.mkdir(parents=True)
    probs = {}
    for cid in ids:
        make_chip(labels, cid)
        with np.load(labels / f"probs_{cid}.npz") as z:
            probs[cid] = z[cid]
    keys = npz_ids or ids
    np.savez(run / "probs_t_best.npz", **{k: probs[ids[i]] for i, k in enumerate(keys)})
    (run / "probs_t_best.json").write_text(json.dumps({"n": len(ids)}))
    data_cfg = OmegaConf.create({"data": {"ignore_index": 255, "gsd_m": GSD, "root": str(data)}})
    rows = pd.DataFrame({"id": list(ids)})
    monkeypatch.setattr(train, "run_dir", lambda cfg, seed: run)
    monkeypatch.setattr(evaluate, "target_config", lambda cfg, target: (data_cfg, "test"))
    monkeypatch.setattr(config, "data_root", lambda cfg: data)
    monkeypatch.setattr(
        dataset, "split_dataset", lambda cfg, split, train: type("D", (), {"rows": rows})()
    )
    calls = []
    real = evaluate._map

    def counting(fn, tasks, workers):
        calls.append(len(tasks))
        return real(fn, tasks, workers)

    monkeypatch.setattr(evaluate, "_map", counting)
    lines = {
        cid: (
            np.array(
                [
                    shapely.to_wkb(
                        LineString(
                            [(X0, Y0 - (r + 0.5) * GSD), (X0 + COLS * GSD, Y0 - (r + 0.5) * GSD)]
                        )
                    )
                    for r in (ROW_A, ROW_B)
                ],
                dtype=object,
            ),
            np.array([1, 3]),
        )
        for cid in ids
    }
    return run, lines, calls, evaluate


def _wc(**kw):
    base = {
        "ckpt": "best",
        "label": "human_fixed",
        "thresholds": [0.5, 0.7, 0.9],
        "max_dist_m": 5.0,
        "lanes": [1, 2, 3],
    }
    return OmegaConf.create(base | kw)


def test_measure_caching(tmp_path, monkeypatch):
    run, lines, calls, _ = _measure_setup(tmp_path, monkeypatch)
    cfg = OmegaConf.create({"name": "x"})
    wc = _wc()
    out = width.measure(cfg, 0, "t", wc, lines, workers=1)
    assert out == run / "width_t_best.csv"
    assert out.is_file()
    assert (run / "width_t_best.json").is_file()
    assert calls == [2]
    df = pd.read_csv(out)
    assert set(df["lanes"].astype(str)) == {"1", "2", "3 or more", "all"}

    assert width.measure(cfg, 0, "t", wc, lines, workers=1) == out
    assert calls == [2]
    width.measure(cfg, 0, "t", wc, lines, force=True, workers=1)
    assert calls == [2, 2]
    width.measure(cfg, 0, "t", _wc(thresholds=[0.5, 0.8]), lines, workers=1)
    assert calls == [2, 2, 2]


def test_measure_errors(tmp_path, monkeypatch):
    run, lines, _calls, _ = _measure_setup(tmp_path / "a", monkeypatch)
    cfg = OmegaConf.create({"name": "x"})
    (run / "probs_t_best.npz").unlink()
    with pytest.raises(FileNotFoundError):
        width.measure(cfg, 0, "t", _wc(), lines, workers=1)
    monkeypatch.undo()
    _, lines, _calls, _ = _measure_setup(tmp_path / "b", monkeypatch, npz_ids=("x1", "x2"))
    with pytest.raises(KeyError):
        width.measure(cfg, 0, "t", _wc(), lines, workers=1)


def _units() -> pd.DataFrame:
    rows = []
    for group, base in (("osm", 8), ("deepglobe", 20)):
        for unit, med in enumerate((base, base + 2)):
            for column in ("label", "0.5", "0.7", "0.9"):
                for lanes in ("1", "2", "3 or more", "all"):
                    rows.append(
                        {
                            "group": group,
                            "run": f"{group}{unit}",
                            "seed": unit,
                            "target": "t",
                            "source": "label" if column == "label" else "prediction",
                            "threshold": np.nan if column == "label" else float(column),
                            "lanes": lanes,
                            "pixels": 100 + 200 * unit,
                            "skeleton": 500,
                            "q25": med - 1.0,
                            "median": float(med),
                            "q75": med + 1.0,
                            "mean": float(med),
                            "column": column,
                        }
                    )
    return pd.DataFrame(rows)


def test_aggregate_and_table():
    m = OmegaConf.create(
        {
            "name": "x",
            "seeds": [0, 1],
            "width": {
                "targets": ["t"],
                "ckpt": "best",
                "label": "human_fixed",
                "thresholds": [0.5, 0.7, 0.9],
                "max_dist_m": 5.0,
                "lanes": [1, 2, 3],
            },
            "report": {"groups": {"osm": ["a"], "deepglobe": ["b"]}},
        }
    )
    agg = width.aggregate(_units(), ["group"])
    assert (agg["units"] == 2).all()
    text = width.table(agg, m)
    lines = text.splitlines()
    assert "Skeleton pixels at 0.5" in lines[0]
    assert "Skeleton pixels at 0.9" in lines[0]
    assert len(lines) == 2 + 8
    body = "\n".join(lines[2:])
    assert "OSM" in body
    assert "DeepGlobe" in body
    cells = [[c.strip() for c in ln.strip("|").split("|")] for ln in lines[2:]]
    assert {c[1] for c in cells} == {"1", "2", "3 or more", "All"}
    assert "9.0 ± 1.4" in body
    assert "21.0 ± 1.4" in body
    assert cells[0][2] == "200"


def test_e_a1_width_matrix():
    from orx.ablate import load_matrix
    from orx.config import load_config

    m = load_matrix("e_a1_width")
    assert m.report.kind == "width"
    assert list(m.width.thresholds) == [0.5, 0.6, 0.7, 0.8]
    assert list(m.width.levels) == [0.7, 0.8, 0.9]
    targets = load_config("e_a1_deepglobe").eval.targets
    assert all(t in targets for t in m.width.targets)


def test_chip_width_hist(tmp_path):
    r = width.chip_width(make_chip(tmp_path, "c1"))
    h = r["hist"]
    assert len(h) == 256
    assert h.sum() == ROWS * COLS
    assert h[255] == (9 + 7 + 7) * COLS
    assert h[200] == 8 * COLS
    assert h[0] == ROWS * COLS - h[255] - h[200]
    cut = width.chip_width(make_chip(tmp_path, "c1", label_ignore_cols=100))["hist"]
    assert cut.sum() == ROWS * (COLS - 100)
    assert cut[255] == (9 + 7 + 7) * (COLS - 100)


def test_measure_probs_csv(tmp_path, monkeypatch):
    run, lines, calls, _ = _measure_setup(tmp_path, monkeypatch)
    cfg = OmegaConf.create({"name": "x"})
    width.measure(cfg, 0, "t", _wc(), lines, workers=1)
    path = run / "width_t_best_probs.csv"
    df = pd.read_csv(path)
    assert len(df) == 256
    assert df["value"].tolist() == list(range(256))
    assert df["pixels"].sum() == 2 * ROWS * COLS
    width.measure(cfg, 0, "t", _wc(), lines, workers=1)
    assert calls == [2]
    path.unlink()
    width.measure(cfg, 0, "t", _wc(), lines, workers=1)
    assert calls == [2, 2]
    assert path.is_file()


def test_first_above():
    expected = {0.5: 128, 0.6: 154, 0.7: 179, 0.8: 205, 0.9: 230}
    for level, value in expected.items():
        assert width.first_above(level) == value
    for level in expected:
        for v in range(256):
            assert (v >= width.first_above(level)) == (v > level * 255), (level, v)


def _hist(unit: int, pixels: dict[int, int]) -> pd.DataFrame:
    full = np.zeros(256, int)
    for v, n in pixels.items():
        full[v] = n
    return pd.DataFrame(
        {
            "group": "g",
            "run": f"r{unit}",
            "seed": unit,
            "target": "t",
            "value": np.arange(256),
            "pixels": full,
        }
    )


def test_shares():
    hist = pd.concat(
        [
            _hist(0, {10: 500, 150: 60, 200: 20, 230: 10, 255: 10}),
            _hist(1, {0: 1000, 129: 30, 200: 10}),
            _hist(2, {0: 100, 100: 50}),
        ],
        ignore_index=True,
    )
    sh = width.shares(hist, [0.7, 0.9]).set_index("seed")
    assert sh.loc[0, "above_0.7"] == pytest.approx(0.4)
    assert sh.loc[0, "above_0.9"] == pytest.approx(0.2)
    assert sh.loc[0, "highest"] == pytest.approx(1.0)
    assert sh.loc[1, "above_0.7"] == pytest.approx(0.25)
    assert sh.loc[1, "above_0.9"] == pytest.approx(0.0)
    assert sh.loc[1, "highest"] == pytest.approx(200 / 255)
    assert np.isnan(sh.loc[2, "above_0.7"])
    assert np.isnan(sh.loc[2, "above_0.9"])
    assert sh.loc[2, "highest"] == pytest.approx(100 / 255)


def test_prob_table():
    m = OmegaConf.create(
        {
            "width": {"targets": ["vegas_w12", "paris_w12"], "levels": [0.7, 0.8, 0.9]},
            "report": {"groups": {"osm": ["a"], "deepglobe": ["b"]}},
        }
    )
    rows = []
    for group, target in (
        ("deepglobe", "paris_w12"),
        ("deepglobe", "vegas_w12"),
        ("osm", "vegas_w12"),
    ):
        for seed in (0, 1):
            rows.append(
                {
                    "group": group,
                    "run": group,
                    "seed": seed,
                    "target": target,
                    "above_0.7": 0.5,
                    "above_0.8": 0.25,
                    "above_0.9": 0.1,
                    "highest": 0.8,
                }
            )
    lines = width.prob_table(pd.DataFrame(rows), m).splitlines()
    head = [c.strip() for c in lines[0].strip("|").split("|")]
    assert head == [
        "Group",
        "Target",
        "Above 0.7",
        "Above 0.8",
        "Above 0.9",
        "Highest probability",
    ]
    cells = [[c.strip() for c in ln.strip("|").split("|")] for ln in lines[2:]]
    assert [c[:2] for c in cells] == [
        ["OSM", "Vegas"],
        ["DeepGlobe", "Vegas"],
        ["DeepGlobe", "Paris"],
    ]
    assert cells[0][2:] == ["0.50 ± 0.00", "0.25 ± 0.00", "0.10 ± 0.00", "0.800 ± 0.000"]
