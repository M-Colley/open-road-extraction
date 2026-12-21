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


WTARGETS, MTARGETS, SEEDS = ["vegas_w12", "paris_w12"], ["vegas", "paris"], [0, 1, 2]
WIDTH = {  # (group, target, seed) -> median width
    ("bce", "vegas_w12", 0): 6.0,
    ("bce", "vegas_w12", 1): 6.5,
    ("bce", "vegas_w12", 2): 7.1,
    ("bce", "paris_w12", 0): 5.2,
    ("bce", "paris_w12", 1): 5.9,
    ("bce", "paris_w12", 2): 5.4,
    ("dice", "vegas_w12", 0): 5.1,
    ("dice", "vegas_w12", 1): 5.8,
    ("dice", "vegas_w12", 2): 6.0,
    ("dice", "paris_w12", 0): 4.9,
    ("dice", "paris_w12", 1): 5.0,
    ("dice", "paris_w12", 2): 5.3,
}
IOU = {
    ("bce", "vegas", 0): 0.60,
    ("bce", "vegas", 1): 0.62,
    ("bce", "vegas", 2): 0.65,
    ("bce", "paris", 0): 0.50,
    ("bce", "paris", 1): 0.52,
    ("bce", "paris", 2): 0.49,
    ("dice", "vegas", 0): 0.66,
    ("dice", "vegas", 1): 0.67,
    ("dice", "vegas", 2): 0.70,
    ("dice", "paris", 0): 0.55,
    ("dice", "paris", 1): 0.53,
    ("dice", "paris", 2): 0.57,
}


def _cmp_matrix():
    return OmegaConf.create(
        {
            "seeds": SEEDS,
            "width": {"ckpt": "best"},
            "report": {
                "groups": {"bce": ["x_bce"], "dice": ["x_dice"]},
                "compare": {
                    "a": "bce",
                    "b": "dice",
                    "threshold": 0.5,
                    "metrics": {"iou": MTARGETS},
                    "alpha": 0.05,
                },
            },
        }
    )


def _cmp_setup(tmp_path, monkeypatch, drop_iou=(), nan_width=()):
    """Patch the lookups of `compare` to `tmp_path`, write the eval JSONs, and return `df`."""
    from orx import config, report

    cfg = OmegaConf.create({"eval": {"targets": WTARGETS + MTARGETS}})
    monkeypatch.setattr(config, "load_config", lambda exp: cfg)
    monkeypatch.setattr(report, "run_name", lambda exp: exp)
    monkeypatch.setattr(
        report, "results_run_dir", lambda name, seed: tmp_path / name / f"seed{seed}"
    )
    rows = []
    for (g, t, s), v in IOU.items():
        if (g, t, s) in drop_iou:
            continue
        folder = tmp_path / f"x_{g}" / f"seed{s}"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"eval_{t}_best.json").write_text(json.dumps({"iou": v, "other": 0.0}))
    for (g, t, s), v in WIDTH.items():
        v = np.nan if (g, t, s) in nan_width else v
        base = {"group": g, "run": f"x_{g}", "target": t, "seed": s}
        rows.append(base | {"column": "0.5", "lanes": "all", "median": v})
        rows.append(base | {"column": "0.6", "lanes": "all", "median": 99.0})
        rows.append(base | {"column": "0.5", "lanes": "1", "median": 99.0})
    return pd.DataFrame(rows)


def _expected(a, b):
    from scipy import stats

    res = stats.ttest_rel(a, b)
    d = np.asarray(a) - np.asarray(b)
    return res, res.confidence_interval(0.95), d.mean() / d.std(ddof=1)


def test_compare_values(tmp_path, monkeypatch):
    from statsmodels.stats.multitest import multipletests

    m = _cmp_matrix()
    df = _cmp_setup(tmp_path, monkeypatch)
    tests, values = width.compare(m, df)
    assert list(tests["outcome"]) == ["width", "iou"]
    assert len(values) == 12 + 12
    keys = [(t, s) for t in WTARGETS for s in SEEDS]
    mkeys = [(t, s) for t in MTARGETS for s in SEEDS]
    samples = {
        "width": ([WIDTH[("bce", *k)] for k in keys], [WIDTH[("dice", *k)] for k in keys]),
        "iou": ([IOU[("bce", *k)] for k in mkeys], [IOU[("dice", *k)] for k in mkeys]),
    }
    for r in tests.itertuples():
        a, b = samples[r.outcome]
        res, ci, dz = _expected(a, b)
        assert (r.pairs, r.dropped) == (6, 0)
        assert r.mean_a == pytest.approx(np.mean(a))
        assert r.mean_b == pytest.approx(np.mean(b))
        assert r.mean_diff == pytest.approx(np.mean(a) - np.mean(b))
        assert r.t == pytest.approx(res.statistic)
        assert r.df == pytest.approx(res.df)
        assert r.p == pytest.approx(res.pvalue)
        assert r.ci_low == pytest.approx(ci.low)
        assert r.ci_high == pytest.approx(ci.high)
        assert r.dz == pytest.approx(dz)
    holm = multipletests(tests["p"].to_numpy(), alpha=0.05, method="holm")[1]
    np.testing.assert_allclose(tests["p_holm"].to_numpy(), holm)


def test_compare_drops_nan_width(tmp_path, monkeypatch):
    df = _cmp_setup(tmp_path, monkeypatch, nan_width={("dice", "paris_w12", 1)})
    tests, _ = width.compare(_cmp_matrix(), df)
    w, i = tests.set_index("outcome").loc["width"], tests.set_index("outcome").loc["iou"]
    assert (w["pairs"], w["dropped"]) == (5, 1)
    assert (i["pairs"], i["dropped"]) == (6, 0)
    keys = [(t, s) for t in WTARGETS for s in SEEDS if (t, s) != ("paris_w12", 1)]
    a = [WIDTH[("bce", *k)] for k in keys]
    b = [WIDTH[("dice", *k)] for k in keys]
    assert w["mean_diff"] == pytest.approx(np.mean(a) - np.mean(b))
    assert w["p"] == pytest.approx(_expected(a, b)[0].pvalue)


def test_compare_drops_missing_json(tmp_path, monkeypatch):
    df = _cmp_setup(tmp_path, monkeypatch, drop_iou={("bce", "vegas", 2)})
    tests, values = width.compare(_cmp_matrix(), df)
    t = tests.set_index("outcome")
    assert (t.loc["iou", "pairs"], t.loc["iou", "dropped"]) == (5, 1)
    assert (t.loc["width", "pairs"], t.loc["width", "dropped"]) == (6, 0)
    assert values["value"].isna().sum() == 1


def _tests_frame(p_holm=0.0123, **kw):
    row = {
        "outcome": "width",
        "a": "bce",
        "b": "dice",
        "pairs": 6,
        "dropped": 0,
        "mean_a": 6.1234,
        "mean_b": 5.4321,
        "mean_diff": 0.6913,
        "ci_low": 0.1,
        "ci_high": 1.2345,
        "t": 2.5,
        "df": 5.0,
        "p": 0.02,
        "p_holm": p_holm,
        "dz": 1.02,
    }
    iou = row | {
        "outcome": "iou",
        "mean_a": 0.5,
        "mean_b": 0.6,
        "mean_diff": -0.1,
        "ci_low": -0.2,
        "ci_high": -0.01,
        "p_holm": 0.0004,
    }
    return pd.DataFrame([row | kw, iou])


def test_compare_table():
    m = _cmp_matrix()
    lines = width.compare_table(_tests_frame(), m).split("\n")
    head = "Outcome | Pairs | BCE only | BCE + Dice | Difference [95% CI] | t | df | p (Holm) | d_z"
    assert lines[0] == f"| {head} |"
    assert lines[1] == "|" + "---|" * 9
    w = [c.strip() for c in lines[2].strip("|").split("|")]
    assert w == [
        "Median width at 0.5 (px)",
        "6",
        "6.12",
        "5.43",
        "0.69 [0.10, 1.23]",
        "2.50",
        "5",
        ".012",
        "1.02",
    ]
    i = [c.strip() for c in lines[3].strip("|").split("|")]
    assert i[0] == "Pooled IoU"
    assert i[2:5] == ["0.500", "0.600", "-0.100 [-0.200, -0.010]"]
    assert i[7] == "< .001"


def test_compare_targets():
    m = _cmp_matrix()
    rows = []
    for (g, t, s), v in WIDTH.items():
        rows.append(("width", g, f"x_{g}", t, s, v))
    for (g, t, s), v in IOU.items():
        rows.append(("iou", g, f"x_{g}", t, s, v))
    values = pd.DataFrame(rows, columns=["outcome", "group", "run", "target", "seed", "value"])
    lines = width.compare_targets(values, m).split("\n")
    head = [c.strip() for c in lines[0].strip("|").split("|")]
    assert head == [
        "Target",
        "Median width at 0.5 (px), BCE only",
        "Median width at 0.5 (px), BCE + Dice",
        "Pooled IoU, BCE only",
        "Pooled IoU, BCE + Dice",
    ]
    assert len(lines) == 4
    assert [ln.split("|")[1].strip() for ln in lines[2:]] == ["Vegas", "Paris"]
    cells = [c.strip() for c in lines[2].strip("|").split("|")]
    wa = [WIDTH[("bce", "vegas_w12", s)] for s in SEEDS]
    wb = [WIDTH[("dice", "vegas_w12", s)] for s in SEEDS]
    ia = [IOU[("bce", "vegas", s)] for s in SEEDS]
    assert cells[1] == f"{np.mean(wa):.2f} ± {np.std(wa, ddof=1):.2f}"
    assert cells[2] == f"{np.mean(wb):.2f} ± {np.std(wb, ddof=1):.2f}"
    assert cells[3] == f"{np.mean(ia):.3f} ± {np.std(ia, ddof=1):.3f}"


def test_e_a9_matrices():
    from orx.ablate import load_matrix

    m, ref = load_matrix("e_a9_width"), load_matrix("e_a1_width")
    assert m.report.kind == "width"
    assert (m.report.compare.a, m.report.compare.b) == ("bce", "dice")
    assert len(m.experiments) == 8
    assert width.settings(m.width) == width.settings(ref.width)
    assert list(m.width.targets) == list(ref.width.targets)
    assert m.width.ckpt == ref.width.ckpt
    assert len(load_matrix("e_a9").eval_targets) == 8


@pytest.mark.parametrize("city", ["vegas", "paris", "shanghai", "khartoum"])
def test_e_a9_exp_configs(city):
    from orx.config import load_config

    new = OmegaConf.to_container(load_config(f"e_a9_{city}"), resolve=True)
    old = OmegaConf.to_container(load_config(f"e_a1_osm_{city}"), resolve=True)
    assert (new["loss"]["dice"], old["loss"]["dice"]) == (0.0, 1.0)
    assert new["name"] != old["name"]
    for cfg in (new, old):
        cfg.pop("name")
        cfg["loss"].pop("dice")
    assert new == old


def test_measure_tag_outputs(tmp_path, monkeypatch):
    run, lines, calls, _ = _measure_setup(tmp_path, monkeypatch)
    cfg = OmegaConf.create({"name": "x"})
    tagged = _wc(tag="_low", thresholds=[0.1, 0.5])
    out = width.measure(cfg, 0, "t", tagged, lines, workers=1)
    assert out == run / "width_t_best_low.csv"
    for name in ("width_t_best_low.csv", "width_t_best_low.json", "width_t_best_low_probs.csv"):
        assert (run / name).is_file()
    assert not (run / "width_t_best.csv").exists()
    assert calls == [2]

    plain = width.measure(cfg, 0, "t", _wc(), lines, workers=1)
    assert plain == run / "width_t_best.csv"
    for name in ("width_t_best.csv", "width_t_best.json", "width_t_best_probs.csv"):
        assert (run / name).is_file()
    assert calls == [2, 2]
    low = json.loads((run / "width_t_best_low.json").read_text())
    base = json.loads((run / "width_t_best.json").read_text())
    assert low["width"]["thresholds"] == [0.1, 0.5]
    assert base["width"]["thresholds"] == [0.5, 0.7, 0.9]

    width.measure(cfg, 0, "t", tagged, lines, workers=1)
    width.measure(cfg, 0, "t", _wc(), lines, workers=1)
    assert calls == [2, 2]
    assert set(pd.read_csv(run / "width_t_best_low.csv")["threshold"].dropna()) == {0.1, 0.5}


def test_load_runs_tag(tmp_path, monkeypatch):
    from orx import config, report

    cfg = OmegaConf.create({"eval": {"targets": ["t"]}})
    monkeypatch.setattr(config, "load_config", lambda exp: cfg)
    monkeypatch.setattr(report, "run_name", lambda exp: exp)
    monkeypatch.setattr(
        report, "results_run_dir", lambda name, seed: tmp_path / name / f"seed{seed}"
    )
    folder = tmp_path / "x_a" / "seed0"
    folder.mkdir(parents=True)
    cols = ["target", "source", "threshold", "lanes", "pixels", "skeleton", "q25", "median"]
    row = ["t", "prediction", 0.1, "all", 1, 1, 1.0]

    def write(name: str, median: float) -> None:
        pd.DataFrame([[*row, median]], columns=cols).to_csv(folder / name, index=False)

    write("width_t_best.csv", 1.0)
    write("width_t_best_low.csv", 2.0)
    write("width_t_best_low_probs.csv", 3.0)

    def matrix(**wc):
        return OmegaConf.create(
            {
                "seeds": [0],
                "width": {"ckpt": "best", "targets": ["t"]} | wc,
                "report": {"groups": {"a": ["x_a"]}},
            }
        )

    assert width.load_runs(matrix())["median"].tolist() == [1.0]
    tagged = width.load_runs(matrix(tag="_low"))
    assert tagged["median"].tolist() == [2.0]
    assert tagged["column"].tolist() == ["0.1"]
    assert width.load_runs(matrix(tag="_low"), "_probs")["median"].tolist() == [3.0]


def test_e_a9_width_low_matrix():
    from orx.ablate import load_matrix

    low, base = load_matrix("e_a9_width_low"), load_matrix("e_a9_width")
    assert low.width.tag == "_low"
    assert list(low.width.thresholds) == [0.1, 0.2, 0.3, 0.4, 0.5]
    assert low.report.get("compare") is None
    assert low.report.kind == "width"
    assert OmegaConf.to_container(low.experiments) == OmegaConf.to_container(base.experiments)
    assert OmegaConf.to_container(low.report.groups) == OmegaConf.to_container(base.report.groups)


def test_table_nan_cells():
    m = OmegaConf.create(
        {
            "width": {"thresholds": [0.5, 0.7, 0.9], "lanes": [1, 2, 3]},
            "report": {"groups": {"osm": ["a"], "deepglobe": ["b"]}},
        }
    )
    df = _units()
    osm = df["group"] == "osm"
    one = df["lanes"] == "1"
    partial = osm & one & (df["column"] == "0.5") & (df["seed"] == 1)
    empty = osm & (df["lanes"] == "2") & (df["column"] == "0.9")
    df.loc[partial | empty, "median"] = np.nan
    agg = width.aggregate(df, ["group"]).set_index(["group", "column", "lanes"])
    assert (agg.loc[("osm", "0.5", "1"), ["units", "measured"]] == [2, 1]).all()
    assert (agg.loc[("osm", "0.9", "2"), ["units", "measured"]] == [2, 0]).all()
    assert (agg.loc[("osm", "label", "1"), ["units", "measured"]] == [2, 2]).all()
    rows = {}
    for ln in width.table(width.aggregate(df, ["group"]), m).splitlines()[2:]:
        c = [x.strip() for x in ln.strip("|").split("|")]
        rows[c[0], c[1]] = c[4:]  # Label, 0.5, 0.7, 0.9
    assert rows["OSM", "1"] == ["9.0 ± 1.4", "8.0 ± 0.0 (n = 1)", "9.0 ± 1.4", "9.0 ± 1.4"]
    assert rows["OSM", "2"] == ["9.0 ± 1.4", "9.0 ± 1.4", "9.0 ± 1.4", "none"]
    assert rows["DeepGlobe", "2"] == ["21.0 ± 1.4"] * 4
    assert "nan" not in width.table(width.aggregate(df, ["group"]), m)


def _tune(run, value: float) -> None:
    (run / "threshold_val_best.json").write_text(json.dumps({"threshold": value}))


def test_measure_tuned_threshold(tmp_path, monkeypatch):
    run, lines, calls, _ = _measure_setup(tmp_path, monkeypatch)
    cfg = OmegaConf.create({"name": "x"})
    wc = _wc(thresholds="tuned", tag="_tuned")
    with pytest.raises(FileNotFoundError, match="threshold_val_best"):
        width.measure(cfg, 0, "t", wc, lines, workers=1)

    def measured() -> set:
        out = width.measure(cfg, 0, "t", wc, lines, workers=1)
        return set(pd.read_csv(out)["threshold"].dropna())

    _tune(run, 0.7)
    assert measured() == {0.7}
    assert measured() == {0.7}
    assert calls == [2]
    _tune(run, 0.9)
    assert measured() == {0.9}
    assert calls == [2, 2]
    stored = json.loads((run / "width_t_best_tuned.json").read_text())
    assert stored["tuned"] == [0.9]
    assert stored["width"]["thresholds"] == "tuned"


def test_measure_numeric_key_is_unchanged(tmp_path, monkeypatch):
    # Outputs written before the tuned thresholds existed stay valid.
    run, lines, _, _ = _measure_setup(tmp_path, monkeypatch)
    _tune(run, 0.7)
    width.measure(OmegaConf.create({"name": "x"}), 0, "t", _wc(), lines, workers=1)
    stored = json.loads((run / "width_t_best.json").read_text())
    assert stored == {
        "width": {
            "label": "human_fixed",
            "thresholds": [0.5, 0.7, 0.9],
            "max_dist_m": 5.0,
            "lanes": [1, 2, 3],
        },
        "probs": {"n": 2},
    }


def test_load_runs_tuned(tmp_path, monkeypatch):
    from orx import config, report

    cfg = OmegaConf.create({"eval": {"targets": ["t"]}})
    monkeypatch.setattr(config, "load_config", lambda exp: cfg)
    monkeypatch.setattr(report, "run_name", lambda exp: exp)
    monkeypatch.setattr(
        report, "results_run_dir", lambda name, seed: tmp_path / name / f"seed{seed}"
    )
    for seed, threshold in enumerate((0.31, 0.62)):
        folder = tmp_path / "x_a" / f"seed{seed}"
        folder.mkdir(parents=True)
        rows = [["label", np.nan], ["prediction", threshold]]
        df = pd.DataFrame(rows, columns=["source", "threshold"])
        df.to_csv(folder / "width_t_best.csv", index=False)
    m = OmegaConf.create(
        {
            "seeds": [0, 1],
            "width": {"ckpt": "best", "targets": ["t"], "thresholds": "tuned"},
            "report": {"groups": {"a": ["x_a"]}},
        }
    )
    assert width.load_runs(m)["column"].tolist() == ["label", "tuned"] * 2


def test_table_tuned():
    m = OmegaConf.create(
        {
            "width": {"thresholds": "tuned", "lanes": [1, 2, 3]},
            "report": {"groups": {"osm": ["a"], "deepglobe": ["b"]}},
        }
    )
    df = _units()
    df = df[df["column"].isin(["label", "0.5"])].replace({"column": {"0.5": "tuned"}})
    lines = width.table(width.aggregate(df, ["group"]), m).splitlines()
    head = [c.strip() for c in lines[0].strip("|").split("|")]
    assert head == [
        "Group",
        "Lanes",
        "Skeleton pixels at the tuned threshold",
        "Label",
        "Tuned threshold",
    ]
    assert lines[1] == "|" + "---|" * 5
    cells = [c.strip() for c in lines[2].strip("|").split("|")]
    assert cells[2:] == ["200", "9.0 ± 1.4", "9.0 ± 1.4"]


def test_compare_unpaired(tmp_path, monkeypatch):
    from scipy import stats

    m = _cmp_matrix()
    m.report.compare.paired = False
    lost = ("dice", "paris_w12", 1)
    df = _cmp_setup(tmp_path, monkeypatch, drop_iou={("bce", "vegas", 2)}, nan_width={lost})
    tests, _ = width.compare(m, df)
    assert {"runs_a", "runs_b", "dropped", "d"} <= set(tests.columns)
    assert not {"pairs", "dz"} & set(tests.columns)
    samples = {
        "width": [
            [v for k, v in WIDTH.items() if k[0] == g and k != lost] for g in ("bce", "dice")
        ],
        "iou": [
            [v for k, v in IOU.items() if k[0] == g and k != ("bce", "vegas", 2)]
            for g in ("bce", "dice")
        ],
    }
    for r in tests.itertuples():
        a, b = samples[r.outcome]
        res = stats.ttest_ind(a, b, equal_var=False)
        ci = res.confidence_interval(0.95)
        assert (r.runs_a, r.runs_b, r.dropped) == (len(a), len(b), 1)
        assert r.mean_diff == pytest.approx(np.mean(a) - np.mean(b))
        assert r.t == pytest.approx(res.statistic)
        assert r.df == pytest.approx(res.df)
        assert r.p == pytest.approx(res.pvalue)
        assert (r.ci_low, r.ci_high) == pytest.approx((ci.low, ci.high))
        pooled = np.sqrt((np.var(a, ddof=1) + np.var(b, ddof=1)) / 2)
        assert r.d == pytest.approx((np.mean(a) - np.mean(b)) / pooled)


def test_compare_tagged_ckpt(tmp_path, monkeypatch):
    m = _cmp_matrix()
    m.report.compare.ckpt = "best_tuned"
    df = _cmp_setup(tmp_path, monkeypatch)
    for (g, t, s), v in IOU.items():
        path = tmp_path / f"x_{g}" / f"seed{s}" / f"eval_{t}_best_tuned.json"
        path.write_text(json.dumps({"iou": v / 2}))
    _, values = width.compare(m, df)
    got = values[values["outcome"] == "iou"]["value"]
    assert sorted(got) == pytest.approx(sorted(v / 2 for v in IOU.values()))


def test_compare_table_unpaired():
    tests = _tests_frame().drop(columns=["pairs", "dz"])
    tests = tests.assign(runs_a=3, runs_b=3, df=3.456, d=1.02)
    lines = width.compare_table(tests, _cmp_matrix()).split("\n")
    head = [c.strip() for c in lines[0].strip("|").split("|")]
    assert (head[1], head[6], head[-1]) == ("Runs", "df", "d")
    cells = [c.strip() for c in lines[2].strip("|").split("|")]
    assert (cells[1], cells[6], cells[-1]) == ("3 vs 3", "3.5", "1.02")
