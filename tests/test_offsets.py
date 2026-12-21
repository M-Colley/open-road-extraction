"""Tests of the offset profiles around the road centers (`orx.offsets`)."""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest
import rasterio
import shapely
from omegaconf import OmegaConf
from rasterio.transform import from_origin
from shapely.geometry import LineString

from orx import ablate, offsets
from orx.ablate import load_matrix

ROWS, COLS, GSD = 40, 30, 0.6
X0, Y0 = 500000.0, 4000000.0
CENTER = 10  # column of the centerline
MAX_PX = 8


def write_raster(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=data.shape[0],
        width=data.shape[1],
        count=1,
        dtype="uint8",
        crs="EPSG:32611",
        transform=from_origin(X0, Y0, GSD, GSD),
    ) as dst:
        dst.write(data, 1)


def centerline(col: int = CENTER) -> np.ndarray:
    x = X0 + (col + 0.5) * GSD
    return np.array([shapely.to_wkb(LineString([(x, Y0), (x, Y0 - ROWS * GSD)]))], dtype=object)


def band(first: int, last: int) -> np.ndarray:
    out = np.zeros((ROWS, COLS), np.uint8)
    out[:, first : last + 1] = 1
    return out


def chip_task(folder, training, control, lines=None, max_px=MAX_PX, **more) -> dict:
    paths = [folder / "training.tif", folder / "control.tif"]
    for path, data in zip(paths, (training, control), strict=True):
        write_raster(path, data)
    return {
        "id": "c1",
        "lines": centerline() if lines is None else lines,
        "labels": [str(p) for p in paths],
        "ignore": 255,
        "max_px": max_px,
    } | more


def brute_force(source, valid, max_px=MAX_PX) -> np.ndarray:
    """Pixel count and source sum per distance to the column of the centerline."""
    dist = np.abs(np.arange(COLS) - CENTER)[None].repeat(ROWS, 0)
    at = [(dist == d) & valid for d in range(max_px + 1)]
    return np.array([[a.sum() for a in at], [source[a].sum() for a in at]], float)


def test_width_at():
    assert offsets.width_at([1, 1, 1, 0, 0], 0.5) == pytest.approx(5.0)
    # The ramp crosses 0.3 between distance 3 (0.4) and distance 4 (0.2).
    assert offsets.width_at([1.0, 0.8, 0.6, 0.4, 0.2], 0.3) == pytest.approx(7.0)
    assert offsets.width_at([1.0, 0.8, 0.6, 0.4, 0.2], 0.55) == pytest.approx(4.5)
    assert math.isnan(offsets.width_at([0.4, 0.4, 0.0], 0.5))
    assert math.isnan(offsets.width_at([1.0, 0.9, 0.8], 0.5))


def test_chip_profile_shifted_label(tmp_path):
    control, training = band(CENTER - 2, CENTER + 2), band(CENTER + 1, CENTER + 5)
    got = offsets.chip_profile(chip_task(tmp_path, training, control))
    assert got.shape == (3, MAX_PX + 1)
    np.testing.assert_array_equal(got[0], [ROWS] + [2 * ROWS] * MAX_PX)
    np.testing.assert_allclose(got[2] / got[0], [1, 1, 1, 0, 0, 0, 0, 0, 0])
    np.testing.assert_allclose(got[1] / got[0], [0, 0.5, 0.5, 0.5, 0.5, 0.5, 0, 0, 0])


def test_chip_profile_ignored_pixels(tmp_path):
    control, training = band(CENTER - 2, CENTER + 2), band(CENTER + 1, CENTER + 5)
    training[:5] = 255
    control[-7:, CENTER:] = 255
    valid = (training != 255) & (control != 255)
    got = offsets.chip_profile(chip_task(tmp_path, training, control))
    expected = brute_force(training == 1, valid)
    np.testing.assert_array_equal(got[:2], expected)
    np.testing.assert_array_equal(got[2], brute_force(control == 1, valid)[1])


def test_chip_profile_probs(tmp_path):
    control = band(CENTER - 2, CENTER + 2)
    control[:3] = 255
    prob = np.random.default_rng(0).integers(0, 256, (ROWS, COLS), dtype=np.uint8)
    np.savez(tmp_path / "p.npz", c1=prob)
    task = chip_task(tmp_path, control, control, probs=str(tmp_path / "p.npz"))
    task["labels"] = task["labels"][1:]
    got = offsets.chip_profile(task)
    assert got.shape == (2, MAX_PX + 1)
    np.testing.assert_allclose(got, brute_force(prob / 255, control != 255))


def test_chip_profile_line_outside(tmp_path):
    label = band(CENTER, CENTER)
    got = offsets.chip_profile(chip_task(tmp_path, label, label, lines=centerline(COLS + 20)))
    np.testing.assert_array_equal(got, np.zeros((3, MAX_PX + 1)))


def test_profile_pools_pixels():
    chips = [np.array([[1.0, 0, 0], [1, 0, 0]]), np.array([[3.0, 2, 0], [0, 1, 0]])]
    df = offsets.profile(chips, ["training"])
    assert df["distance_px"].tolist() == [0, 1, 2]
    assert df["pixels"].tolist() == [4, 2, 0]
    assert df["share"].iloc[:2].tolist() == [0.25, 0.5]  # the mean of the chip shares is 0.5
    assert math.isnan(df["share"].iloc[2])


@pytest.fixture
def track(tmp_path, monkeypatch):
    """Two experiments, `a` and `b`, that train on the same labels, with two seeds."""
    from orx import config, evaluate, paths, train, width
    from orx.data import dataset

    data = tmp_path / "data"
    for cid in ("c1", "c2", "c3", "t1", "t2"):
        write_raster(data / "labels" / "osm" / f"{cid}.tif", band(CENTER + 1, CENTER + 5))
        write_raster(data / "labels" / "human" / f"{cid}.tif", band(CENTER - 2, CENTER + 2))
    for exp, value in (("a", 255), ("b", 51)):
        for seed in (0, 1):
            run = tmp_path / "runs" / exp / f"seed{seed}"
            run.mkdir(parents=True)
            prob = band(CENTER - 2, CENTER + 2) * np.uint8(value)
            np.savez(run / "probs_t_best.npz", t1=prob, t2=prob)
            (run / "probs_t_best.json").write_text(json.dumps({"tta": False}))

    def cfg(name):
        own = {"targets": {"t": {}}}
        return OmegaConf.create({"name": name, "data": {"ignore_index": 255}, "eval": own})

    def split_dataset(cfg, split, train):
        ids = ["c1", "c2", "c3"] if split == "train" else ["t1", "t2"]
        rows = pd.DataFrame({"id": ids, "mask": [f"labels/osm/{i}.tif" for i in ids]})
        return type("D", (), {"rows": rows})()

    lines = pd.DataFrame({"id": ["c1", "c2", "t1", "t2"], "lanes": 1, "wkb": [centerline()[0]] * 4})
    tasks = []
    real = evaluate._map

    def counting(fn, todo, workers):
        tasks.append([t["id"] for t in todo])
        return real(fn, todo, workers)

    monkeypatch.setattr(config, "load_config", cfg)
    monkeypatch.setattr(config, "data_root", lambda cfg: data)
    monkeypatch.setattr(dataset, "split_dataset", split_dataset)
    monkeypatch.setattr(evaluate, "target_config", lambda cfg, target: (cfg, "test"))
    monkeypatch.setattr(evaluate, "_map", counting)
    monkeypatch.setattr(train, "run_dir", lambda cfg, s: tmp_path / "runs" / cfg.name / f"seed{s}")
    monkeypatch.setattr(width, "lane_lines", lambda: lines)
    monkeypatch.setattr(paths, "results_dir", lambda: tmp_path / "results")
    monkeypatch.setattr(ablate, "load_config", cfg)
    m = OmegaConf.create(
        {
            "name": "x",
            "experiments": ["a", "b"],
            "seeds": [0, 1],
            "offsets": {"targets": ["t"], "ckpt": "best", "control": "human", "max_px": MAX_PX},
        }
    )
    return m, tmp_path, tasks


def test_run_profiles(track):
    m, tmp, tasks = track
    out = offsets.run(m, workers=1)
    assert out == tmp / "results" / "x" / "profiles.csv"
    # The labels are read once for both experiments, and c3 has no centerline.
    assert tasks == [["c1", "c2"] + ["t1", "t2"] * 4]
    df = pd.read_csv(out)
    n = MAX_PX + 1
    labels = df[df["source"] != "prediction"]
    assert labels["seed"].isna().all()
    assert set(labels["target"]) == {"train"}
    assert labels.groupby(["run", "source"]).size().to_dict() == {
        (run, source): n for run in ("a", "b") for source in ("control", "training")
    }
    predicted = df[df["source"] == "prediction"]
    assert predicted.groupby(["run", "seed", "target"]).size().to_dict() == {
        (run, seed, "t"): n for run in ("a", "b") for seed in (0, 1)
    }
    one = df[(df["run"] == "b") & (df["source"] == "prediction") & (df["seed"] == 1)]
    np.testing.assert_allclose(one["share"], [0.2] * 3 + [0.0] * 6, rtol=1e-5)
    assert one["pixels"].tolist() == [2 * ROWS] + [4 * ROWS] * MAX_PX
    train_b = labels[(labels["run"] == "b") & (labels["source"] == "training")]
    np.testing.assert_allclose(train_b["share"], [0] + [0.5] * 5 + [0] * 3)


def test_run_cache(track, monkeypatch):
    from orx import evaluate

    m, tmp, tasks = track
    out = offsets.run(m, workers=1)

    def forbidden(*args):
        raise AssertionError("recomputed")

    with monkeypatch.context() as mp:
        mp.setattr(evaluate, "_map", forbidden)
        assert offsets.run(m, workers=1) == out
        with pytest.raises(AssertionError, match="recomputed"):
            offsets.run(m, force=True, workers=1)
    assert len(tasks) == 1
    m.offsets.max_px = MAX_PX - 2
    offsets.run(m, workers=1)
    assert len(tasks) == 2
    assert pd.read_csv(out)["distance_px"].max() == MAX_PX - 2
    (tmp / "runs" / "a" / "seed1" / "probs_t_best.json").write_text(json.dumps({"tta": True}))
    offsets.run(m, workers=1)
    assert len(tasks) == 3


PROFILES = {
    "control": [1.0, 1.0, 1.0, 0.0, 0.0],
    "training": [0.4, 0.4, 0.2, 0.0, 0.0],  # starts below the threshold 0.5
}
GROUPS = {"bce": {"t1": "x1", "t2": "x2"}, "dice": {"t1": "y1", "t2": "y2"}}


@pytest.fixture
def results(tmp_path, monkeypatch):
    """`profiles.csv` and `width_units.csv` of two groups, two targets, and two seeds."""
    from orx import config, paths, report

    own = {exp: target for runs in GROUPS.values() for target, exp in runs.items()}
    cfg = lambda exp: OmegaConf.create({"eval": {"targets": [own[exp]]}})  # noqa: E731
    monkeypatch.setattr(config, "load_config", cfg)
    monkeypatch.setattr(report, "run_name", lambda exp: exp)
    monkeypatch.setattr(paths, "results_dir", lambda: tmp_path)
    profiles, widths = [], []

    def add(run, seed, target, source, share):
        for d, v in enumerate(share):
            profiles.append([run, seed, target, source, d, 10, v])

    for group, exps in GROUPS.items():
        for target, exp in exps.items():
            for source, share in PROFILES.items():
                add(exp, None, "train", source, share)
            for seed in (0, 1):
                add(exp, seed, target, "prediction", [0.8 + 0.1 * seed, 0.6, 0.2, 0.0, 0.0])
                base = 4.0 + seed + (2.0 if group == "dice" else 0.0)
                for threshold in (0.2, 0.5):
                    median = base + threshold
                    widths.append([exp, seed, target, "prediction", threshold, "all", median])
                    widths.append([exp, seed, target, "prediction", threshold, "1", 99.0])
                    widths.append([exp, seed, target, "label", threshold, "all", 99.0])
    cols = ["run", "seed", "target", "source", "distance_px", "pixels", "share"]
    (tmp_path / "x").mkdir()
    df = pd.DataFrame(profiles, columns=cols).astype({"seed": "Int64"})
    df.sample(frac=1, random_state=0).to_csv(tmp_path / "x" / "profiles.csv", index=False)
    cols = ["run", "seed", "target", "source", "threshold", "lanes", "median"]
    (tmp_path / "ref").mkdir()
    pd.DataFrame(widths, columns=cols).to_csv(tmp_path / "ref" / "width_units.csv", index=False)
    m = OmegaConf.create(
        {
            "name": "x",
            "seeds": [0, 1],
            "offsets": {"targets": ["t1", "t2"], "thresholds": [0.2, 0.5]},
            "report": {
                "measured": "ref",
                "groups": {g: list(exps.values()) for g, exps in GROUPS.items()},
            },
        }
    )
    return m, tmp_path


def test_spread(results):
    sp = offsets.spread(results[0])
    labels = sp[sp["source"].isin(PROFILES)]
    assert sorted(zip(labels["target"], labels["source"], strict=True)) == [
        (t, s) for t in ("t1", "t2") for s in ("control", "training")
    ]
    assert labels["seed"].isna().all()
    control = labels[labels["source"] == "control"].iloc[0]
    assert (control["center"], control["fwhm"]) == (1.0, pytest.approx(5.0))
    assert (control["w0.2"], control["w0.5"]) == (pytest.approx(5.6), pytest.approx(5.0))
    training = labels[labels["source"] == "training"].iloc[0]
    assert (training["center"], training["fwhm"]) == (0.4, pytest.approx(4.0))
    assert training["w0.2"] == pytest.approx(4.0)
    assert math.isnan(training["w0.5"])
    runs = sp[sp["source"] == "dice"].set_index(["target", "seed"])
    assert len(runs) == 4
    assert runs.loc[("t2", 1), "center"] == pytest.approx(0.9)
    assert runs.loc[("t2", 1), ["w0.2", "w0.5"]].tolist() == pytest.approx([7.2, 7.5])


def test_table(results):
    m = results[0]
    lines = offsets.table(offsets.spread(m), m).splitlines()
    cells = [[c.strip() for c in ln.strip("|").split("|")] for ln in lines]
    assert cells[0] == ["Held out", "Source", "Value at the center", "FWHM (px)", "0.2", "0.5"]
    body = cells[2:]
    sources = ["Control labels", "Training labels", "BCE only", "BCE + Dice"]
    assert [c[:2] for c in body] == [[t, s] for t in ("t1", "t2", "All") for s in sources]
    rows = {(c[0], c[1]): c[2:] for c in body}
    assert rows["t1", "Control labels"] == ["1.00", "5.0", "5.6", "5.0"]
    assert rows["t1", "Training labels"] == ["0.40", "4.0", "4.0", "none"]
    assert rows["All", "Training labels"][-1] == "none"
    # Seeds 0 and 1 have the widths 4.2 and 5.2 at the threshold 0.2.
    assert rows["t1", "BCE only"][0] == "0.85 ± 0.07"
    assert rows["t1", "BCE only"][2] == "4.7 ± 0.7"
    assert rows["All", "BCE + Dice"][3] == "7.0 ± 0.6"


def test_report_fills_document(results):
    m, tmp = results
    doc = tmp / "report.md"
    other = "<!-- table: y: spread -->\nkeep\n<!-- /table -->\n"
    doc.write_text("<!-- table: x: spread -->\nold\n<!-- /table -->\n" + other, encoding="utf-8")
    sp, means = offsets.report(m, doc=doc)
    assert len(pd.read_csv(tmp / "x" / "spread.csv")) == len(sp) == 12
    text = doc.read_text(encoding="utf-8")
    assert offsets.table(sp, m) in text
    assert "\nold\n" not in text
    assert other in text
    assert means["source"].tolist() == ["control", "training", "bce", "dice"]
    centers = means.set_index("source")["center"]
    assert centers[["control", "bce"]].tolist() == pytest.approx([1.0, 0.85])


def test_orx_report_returns_both_tables(results, monkeypatch):
    from orx import paths, report

    m, tmp = results
    monkeypatch.setattr(paths, "repo_root", lambda: tmp)  # keeps docs/report.md untouched
    m.report.kind = "offsets"
    path = tmp / "m.yaml"
    path.write_text(OmegaConf.to_yaml(m))
    sp, means = report.run(path, copy=False)
    assert len(sp) == 12
    assert len(means) == 4


def test_e_a9_offsets_matrix():
    m = load_matrix("e_a9_offsets")
    assert m.report.kind == "offsets"
    assert m.width is None
    measured = load_matrix(m.report.measured)
    assert set(m.offsets.thresholds) <= set(measured.width.thresholds)
    assert list(measured.width.targets) == list(m.offsets.targets)


def test_ablate_offsets_failure(tmp_path, monkeypatch):
    def boom(m):
        raise RuntimeError("boom")

    monkeypatch.setattr(offsets, "run", boom)
    path = tmp_path / "m.yaml"
    path.write_text("experiments: [a]\nseeds: [0]\noffsets: {ckpt: best}\n")
    assert ablate.run(path, stages=("offsets",)) == ["offsets"]
