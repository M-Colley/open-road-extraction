"""Tests of the thresholds tuned on validation data (`orx.evaluate.tune_threshold`)."""

from __future__ import annotations

import copy
import json

import numpy as np
import pytest
import rasterio
from omegaconf import OmegaConf
from rasterio.transform import from_origin

import orx.evaluate as ev
from orx import ablate
from orx.config import load_config
from orx.data.synth_roads import make_dataset
from orx.metrics import confusion_counts, first_above, iou_curve, tile_histogram
from orx.train import fit

OVERRIDES = [
    "train.max_steps=4",
    "train.val_every_steps=2",
    "data.crop=64",
    "train.batch_size=2",
    "eval.batch_size=2",
]
MATRICES = [
    "e_a1_tuned",
    "e_a3_tuned",
    "e_a5_tuned",
    "e_a7_tuned",
    "e_a9_tuned",
    "e_a9_tuned_last",
    "e_a7_width",
    "e_a7_width_tuned",
]


def test_first_above():
    for level in ev.THRESHOLDS:
        first = first_above(level)
        assert [v >= first for v in range(256)] == [v > level * 255 for v in range(256)]


def test_iou_curve_matches_pooled_counts(tmp_path):
    rng = np.random.default_rng(0)
    tiles, hists = [], []
    for i in range(2):
        mask = rng.choice(np.array([0, 1, 255], np.uint8), size=(40, 50), p=[0.6, 0.3, 0.1])
        prob = rng.integers(0, 256, size=mask.shape, dtype=np.uint8)
        path = tmp_path / f"{i}.tif"
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            height=40,
            width=50,
            count=1,
            dtype="uint8",
            crs="EPSG:32611",
            transform=from_origin(500000, 4000000, 1, 1),
        ) as dst:
            dst.write(mask, 1)
        tiles.append((prob, mask))
        hists.append(tile_histogram({"mask": path, "prob": prob, "ignore": 255}))
    road, background = np.sum(hists, axis=0)
    assert road.sum() + background.sum() == sum((m != 255).sum() for _, m in tiles)
    thresholds = [0.0, 0.01, 0.25, 0.5, 0.7, 0.9, 0.99, 1.0]
    expected = []
    for t in thresholds:
        counts = [confusion_counts(p > t * 255, m == 1, m != 255) for p, m in tiles]
        tp, fp, fn = (sum(c[k] for c in counts) for k in ("tp", "fp", "fn"))
        expected.append(tp / (tp + fp + fn))
    np.testing.assert_allclose(iou_curve(road, background, thresholds), expected)


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    base = tmp_path_factory.mktemp("threshold")
    mp = pytest.MonkeyPatch()
    mp.setenv("ORX_RUNS_DIR", str(base / "runs"))
    root = base / "data"
    make_dataset(root, counts={"train": 4, "val": 2, "test": 2}, size=64)
    cfg = load_config("smoke", OVERRIDES)
    cfg.data.root = str(root)
    run = fit(cfg, 0)
    yield cfg, run
    mp.undo()


def test_tune_threshold(env, monkeypatch):
    cfg, run = env
    threshold = ev.tune_threshold(cfg, 0, device="cpu", workers=1)
    path = run / "threshold_val_best.json"
    out = json.loads(path.read_text())
    at_default = ev.evaluate(cfg, 0, split="val", device="cpu", workers=1)["iou"]
    assert out["iou_at_default"] == pytest.approx(at_default)
    assert out["n_tiles"] == 2
    assert len(out["curve"]) == len(ev.THRESHOLDS)
    best = int(np.argmax(out["curve"]))  # the first maximum
    assert threshold == out["threshold"] == ev.THRESHOLDS[best]
    assert out["iou"] == pytest.approx(out["curve"][best])
    assert out["iou"] >= out["iou_at_default"]

    def forbidden(*args, **kw):
        raise AssertionError("recomputed")

    monkeypatch.setattr(ev, "_map", forbidden)
    assert ev.tune_threshold(cfg, 0, device="cpu") == threshold
    with pytest.raises(AssertionError, match="recomputed"):
        ev.tune_threshold(cfg, 0, force=True, device="cpu")


def test_tune_threshold_last_ckpt(env):
    cfg, run = env
    ev.tune_threshold(cfg, 0, ckpt="last", device="cpu", workers=1)
    assert (run / "threshold_val_last.json").is_file()
    assert (run / "probs_val_last.npz").is_file()


def test_tune_threshold_needs_a_road_run(env):
    cfg = copy.deepcopy(env[0])
    OmegaConf.set_struct(cfg, False)
    cfg.task = "layers"
    with pytest.raises(ValueError, match="Track A"):
        ev.tune_threshold(cfg, 0, device="cpu")


@pytest.fixture
def stage(tmp_path, monkeypatch):
    calls = {"tune": [], "eval": []}
    own = {"a": {"t1": {}, "t2": {}}, "b": {"t2": {}, "t3": {}}}
    monkeypatch.setattr(
        ablate,
        "load_config",
        lambda exp: OmegaConf.create(
            {"name": exp, "eval": {"threshold": 0.5, "targets": own[exp]}}
        ),
    )
    monkeypatch.setattr(ablate, "free_cuda_memory", lambda: None)

    def tune(cfg, seed, **kw):
        calls["tune"].append((cfg.name, seed, kw))
        if (cfg.name, seed) == ("a", 1):
            raise RuntimeError("boom")
        return {"a": 0.25, "b": 0.75}[cfg.name]

    def evaluate(cfg, seed, **kw):
        calls["eval"].append((cfg.name, seed, cfg.eval.threshold, kw))

    monkeypatch.setattr(ev, "tune_threshold", tune)
    monkeypatch.setattr(ev, "evaluate", evaluate)
    return tmp_path, calls


def write_m(path, **extra):
    m = {"experiments": ["a", "b"], "seeds": [0, 1], **extra}
    path.write_text(OmegaConf.to_yaml(OmegaConf.create(m)))
    return path


def test_ablate_threshold_stage(stage):
    tmp, calls = stage
    path = write_m(
        tmp / "m.yaml", threshold={"ckpt": "last", "tag": "tuned"}, eval_targets=["t1", "t3"]
    )
    assert ablate.run(path, stages=("threshold",), device="cpu") == ["threshold a seed 1"]
    assert [(c[0], c[1]) for c in calls["tune"]] == [("a", 0), ("b", 0), ("a", 1), ("b", 1)]
    assert all(c[2] == {"ckpt": "last", "device": "cpu"} for c in calls["tune"])
    kw = {"ckpt": "last", "device": "cpu", "tag": "tuned"}
    assert calls["eval"] == [
        ("a", 0, 0.25, kw | {"target": "t1"}),
        ("b", 0, 0.75, kw | {"target": "t3"}),
        ("b", 1, 0.75, kw | {"target": "t3"}),
    ]


def test_ablate_threshold_needs_a_section(stage):
    tmp, calls = stage
    assert ablate.run(write_m(tmp / "m.yaml"), stages=("threshold",)) == []
    assert calls == {"tune": [], "eval": []}


def test_ablate_threshold_unknown_target(stage):
    tmp, calls = stage
    path = write_m(tmp / "m.yaml", threshold={"ckpt": "best", "tag": "x"}, eval_targets=["t9"])
    with pytest.raises(ValueError, match="t9"):
        ablate.run(path, stages=("threshold",))
    assert calls == {"tune": [], "eval": []}


@pytest.mark.parametrize("name", MATRICES)
def test_matrix_references_resolve(name):
    m = ablate.load_matrix(name)
    r = m.report
    exps = {e for e, _ in ablate.runs(m)}
    exps |= set((r.get("arms") or {}).values())
    exps |= {e for g in (r.get("groups") or {}).values() for e in g}
    for exp in exps:
        assert load_config(exp).name
    ablate.check_targets(m)
    if not m.get("threshold"):
        return
    tagged = f"{m.threshold.ckpt}_{m.threshold.tag}"
    if "_" in str(r.get("ckpt") or ""):
        assert r.ckpt == tagged
    if name.startswith("e_a9"):
        assert r.compare.ckpt == tagged
        assert m.width.ckpt == m.threshold.ckpt
        assert m.width.thresholds == r.compare.threshold == "tuned"
