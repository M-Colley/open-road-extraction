import copy
import json
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool

import numpy as np
import pytest
import rasterio
import shapely
import torch
from affine import Affine
from omegaconf import OmegaConf

from orx.config import load_config
from orx.data.dataset import split_dataset
from orx.data.synth_roads import make_dataset
from orx.evaluate import _map, _pool, batches, cached_probs, d4, evaluate, settings
from orx.metrics import tile_metrics
from orx.train import fit

OVERRIDES = [
    "train.max_steps=4",
    "train.val_every_steps=2",
    "data.crop=64",
    "train.batch_size=2",
    "eval.batch_size=2",
]
SIZE = 64


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    base = tmp_path_factory.mktemp("evaluate")
    mp = pytest.MonkeyPatch()
    mp.setenv("ORX_RUNS_DIR", str(base / "runs"))
    root = base / "data"
    make_dataset(root, counts={"train": 4, "val": 2, "test": 2}, size=SIZE)
    cfg = load_config("smoke", OVERRIDES)
    cfg.data.root = str(root)
    run = fit(cfg, 0)
    yield cfg, run
    mp.undo()


def test_d4_identity():
    x = torch.randn(2, 3, 16, 24)
    assert torch.allclose(d4(lambda t: t)(x), x, atol=1e-6)


def test_d4_matches_explicit_mean():
    def predict(t):
        return t * torch.linspace(1.0, 2.0, t.shape[-1])

    x = torch.randn(2, 1, 16, 24)
    forward = [lambda t, k=k: torch.rot90(t, k, (2, 3)) for k in range(4)]
    inverse = [lambda t, k=k: torch.rot90(t, -k, (2, 3)) for k in range(4)]
    outs = [g(predict(f(x))) for f, g in zip(forward, inverse, strict=True)]
    # Flip the rotated input, and undo the flip before the inverse rotation.
    outs += [
        g(torch.flip(predict(torch.flip(f(x), [3])), [3]))
        for f, g in zip(forward, inverse, strict=True)
    ]
    expected = torch.stack(outs).mean(0)
    assert len(outs) == 8
    got = d4(predict)(x)
    assert torch.allclose(got, expected, atol=1e-6)
    assert not torch.allclose(got, predict(x), atol=1e-3)


@pytest.mark.parametrize(("small", "workers"), [(2, 0), (1, 3)])
def test_small_sets_start_no_loader_process(env, monkeypatch, small, workers):
    import orx.evaluate

    cfg, run = copy.deepcopy(env[0]), env[1]
    cfg.eval.num_workers = 3
    seen = []

    def loader(ds, **kwargs):
        seen.append((len(ds), kwargs["num_workers"]))
        return []

    monkeypatch.setattr(orx.evaluate, "DataLoader", loader)
    monkeypatch.setattr(orx.evaluate, "SMALL_SET", small)
    dev = torch.device("cpu")
    cached_probs(run, "loader", cfg, "test", "last", settings(cfg), True, dev)
    assert seen == [(2, workers)]


def test_batches_read_with_one_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(3)
    try:

        class Threads(torch.utils.data.Dataset):
            def __len__(self):
                return 4

            def __getitem__(self, i):
                return torch.get_num_threads()

        outside = []
        for batch in batches(torch.utils.data.DataLoader(Threads(), batch_size=2)):
            assert batch.tolist() == [1, 1]
            outside.append(torch.get_num_threads())
        assert outside == [3, 3]
        assert torch.get_num_threads() == 3
    finally:
        torch.set_num_threads(before)


def test_map_keeps_one_pool_and_replaces_a_broken_one(monkeypatch):
    import orx.evaluate

    started = []

    class Pool(ThreadPoolExecutor):
        def __init__(self, workers):
            super().__init__(workers)
            started.append(workers)

        def map(self, fn, tasks, chunksize):
            if len(started) == 1 and fn is str:
                raise BrokenProcessPool
            return super().map(fn, tasks)

    monkeypatch.setattr(orx.evaluate, "ProcessPoolExecutor", Pool)
    _pool.cache_clear()
    try:
        tasks = list(range(-16, 0))
        assert _map(abs, tasks[1:], 2) == [abs(t) for t in tasks[1:]]
        assert started == []  # few tasks run in this process
        for _ in range(2):
            assert _map(abs, tasks, 2) == [abs(t) for t in tasks]
        assert started == [2]
        with pytest.raises(BrokenProcessPool):
            _map(str, tasks, 2)
        assert _map(str, tasks, 2) == [str(t) for t in tasks]
        assert started == [2, 2]
    finally:
        _pool.cache_clear()


def test_evaluate_probs_and_settings(env):
    cfg, run = env
    s = evaluate(cfg, 0, split="test", device="cpu")
    ids = set(split_dataset(cfg, "test", train=False).rows["id"].astype(str))
    with np.load(run / "probs_test_best.npz") as z:
        assert set(z.files) == ids
        for k in z.files:
            assert z[k].dtype == np.uint8
            assert z[k].shape == (SIZE, SIZE)
    out = json.loads((run / "eval_test_best.json").read_text())
    assert out["settings"] == settings(cfg)
    assert s["settings"] == settings(cfg)


def test_evaluate_cache_and_tta_recompute(env):
    cfg, run = env
    cfg = copy.deepcopy(cfg)
    out_json = run / "eval_val_best.json"
    evaluate(cfg, 0, split="val", device="cpu")
    before = out_json.stat().st_mtime_ns
    evaluate(cfg, 0, split="val", device="cpu")
    assert out_json.stat().st_mtime_ns == before
    cfg.eval.tta = True
    evaluate(cfg, 0, split="val", device="cpu")
    assert json.loads(out_json.read_text())["settings"]["tta"] is True
    assert json.loads((run / "probs_val_best.json").read_text())["tta"] is True


def test_evaluate_reuses_legacy_output(env):
    cfg, run = env
    evaluate(cfg, 0, split="test", ckpt="last", device="cpu")
    out_json = run / "eval_test_last.json"
    legacy = json.loads(out_json.read_text())
    del legacy["settings"]
    out_json.write_text(json.dumps(legacy))
    before = out_json.stat().st_mtime_ns
    got = evaluate(cfg, 0, split="test", ckpt="last", device="cpu")
    assert got == legacy
    assert out_json.stat().st_mtime_ns == before
    # Non-default settings do not match a legacy output.
    other = copy.deepcopy(cfg)
    other.eval.tta = True
    got = evaluate(other, 0, split="test", ckpt="last", device="cpu")
    assert got["settings"]["tta"] is True


def test_evaluate_sliding_window_tta(env):
    cfg, run = env
    cfg = copy.deepcopy(cfg)
    cfg.eval.tta = True
    cfg.eval.sliding_window = {"roi": 32, "overlap": 0.5}
    s = evaluate(cfg, 0, split="val", ckpt="last", device="cpu", force=True)
    assert s["settings"]["sliding_window"] == {"roi": 32, "overlap": 0.5}
    with np.load(run / "probs_val_last.npz") as z:
        for k in z.files:
            assert z[k].dtype == np.uint8
            assert z[k].shape == (SIZE, SIZE)
            assert 0 <= int(z[k].min()) <= int(z[k].max()) <= 255
    assert OmegaConf.is_config(cfg.eval.sliding_window)


def _road_raster(path, n=200, band=5):
    mask = np.zeros((n, n), np.uint8)
    mid = n // 2
    mask[mid - band // 2 : mid + band // 2 + 1, :] = 1
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=n,
        width=n,
        count=1,
        dtype="uint8",
        crs="EPSG:32611",
        transform=Affine(0.5, 0, 0, 0, -0.5, 100),
    ) as dst:
        dst.write(mask, 1)
    return mask


def _task(path, prob, gt):
    return {
        "id": "t",
        "prob": prob,
        "mask": path,
        "threshold": 0.5,
        "tol_px": 2 / 0.5,
        "ignore": 255,
        "gt": gt,
    }


def test_tile_metrics_apls(tmp_path):
    path = tmp_path / "mask.tif"
    mask = _road_raster(path)
    prob = np.where(mask == 1, 255, 0).astype(np.uint8)
    # Rows 98 to 102 span y = 48.5 to 51.0, so the centerline is y = 49.75.
    line = shapely.LineString([(0, 49.75), (100, 49.75)])
    wkb = shapely.to_wkb(shapely.MultiLineString([line]))
    out = tile_metrics(_task(path, prob, wkb))
    assert out["apls"] > 0.9
    assert out["gt_len_m"] > 0
    assert out["prop_len_m"] > 0
    zero = tile_metrics(_task(path, np.zeros_like(prob), wkb))
    assert zero["apls"] == 0.0
    empty = tile_metrics(_task(path, prob, shapely.to_wkb(shapely.MultiLineString())))
    assert np.isnan(empty["apls"])
