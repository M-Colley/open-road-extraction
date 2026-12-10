"""End-to-end CPU tests of Track B: tiny runs on synthetic scenes, then evaluation."""

import json

import numpy as np
import pandas as pd
import pytest

from orx.config import load_config
from orx.data import synth_layers as sl
from orx.markings import evaluate_layers, predict_target
from orx.train import fit, run_dir

pytestmark = [
    pytest.mark.filterwarnings("ignore::rasterio.errors.NotGeoreferencedWarning"),
    pytest.mark.filterwarnings("ignore::UserWarning"),
    pytest.mark.filterwarnings("ignore::DeprecationWarning"),
]

SUMMARY_KEYS = ("miou", "iou_surface", "line_f1_1px", "line_f1_3px", "inst_f1_crossing")


@pytest.fixture(scope="module")
def scenes(tmp_path_factory):
    """Six 128 px scenes at 0.32 m; the last two form the validation split."""
    root = tmp_path_factory.mktemp("synth")
    df = sl.generate(root, 6, {"px": 128, "gsd": 0.32, "seed": 3}, workers=1)
    df["split"] = ["train"] * 4 + ["val"] * 2
    df.to_csv(root / "manifest.csv", index=False)
    return root


@pytest.fixture
def env(tmp_path, monkeypatch, scenes):
    monkeypatch.setenv("ORX_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("ORX_RUNS_DIR", str(tmp_path / "runs"))
    return scenes


def make_cfg(root, name, **extra):
    over = {
        "name": name,
        "data.root": root.as_posix(),
        "data.manifest": "manifest.csv",
        "data.gsd_m": 0.32,
        "data.crop": 64,
        "data.sampling.class_uniform": 0,
        "data.num_workers": 0,
        "eval.num_workers": 0,
        "eval.batch_size": 1,
        "train.batch_size": 2,
        "train.max_steps": 2,
        "train.val_every_steps": 1,
        "train.accelerator": "cpu",
        "train.progress_bar": False,
        "model.encoder": "resnet18",
        "model.weights": "null",
        **extra,
    }
    return load_config("b_layers_real", [f"{k}={v}" for k, v in over.items()])


def check_run(run):
    assert json.loads((run / "done.json").read_text())["global_step"] == 2
    for name in ("best.ckpt", "last.ckpt"):
        assert (run / "checkpoints" / name).is_file()
    assert (run / "config.yaml").is_file() and (run / "manifest.csv").is_file()


def check_eval(cfg, run):
    out = evaluate_layers(cfg, 0, split="val", workers=1, device="cpu")
    for k in SUMMARY_KEYS:
        assert k in out
    assert out["n_tiles"] == 2 and out["split"] == "val"
    tiles = pd.read_csv(run / "eval_val_best_tiles.csv")
    assert len(tiles) == 2
    assert (run / "eval_val_best.json").is_file()
    assert evaluate_layers(cfg, 0, split="val", workers=1, device="cpu") == out  # cached
    return out


def test_layers_fit_and_eval(env):
    cfg = make_cfg(env, "tb_layers")
    run = fit(cfg, 0)
    check_run(run)
    first = json.loads((run / "done.json").read_text())
    assert fit(cfg, 0) == run  # cached: skipped
    assert json.loads((run / "done.json").read_text()) == first
    check_eval(cfg, run)


def test_flat_fit_and_eval(env):
    cfg = make_cfg(env, "tb_flat", task="flat", **{"model.classes": 6})
    run = fit(cfg, 0)
    check_run(run)
    check_eval(cfg, run)


def test_mixed_sources(env):
    src = {"root": env.as_posix(), "manifest": "manifest.csv"}
    cfg = make_cfg(env, "tb_mix", **{"data.mix": "[1, 1]"})
    cfg.data.train_sources = [src, src]
    run = fit(cfg, 0)
    check_run(run)
    manifest = pd.read_csv(run / "manifest.csv")
    assert (manifest["split"] == "train").sum() == 8  # both sources contribute their 4 scenes


def test_mix_must_sum_to_batch_size(env):
    src = {"root": env.as_posix(), "manifest": "manifest.csv"}
    cfg = make_cfg(env, "tb_badmix", **{"data.mix": "[1, 2]"})
    cfg.data.train_sources = [src, src]
    with pytest.raises(ValueError, match=r"data.mix"):
        fit(cfg, 0)


def test_model_gsd_twice_stored(env):
    cfg = make_cfg(env, "tb_gsd", **{"data.model_gsd_m": 0.64})
    run = fit(cfg, 0)
    check_run(run)
    out = check_eval(cfg, run)
    assert out["settings"]["model_gsd_m"] == 0.64


def test_class_uniform_fit_with_centroids(env):
    """Class-uniform crops on a source that carries centroids.csv."""
    from orx.data.nl_labels import _cell_centroids

    rows = pd.read_csv(env / "manifest.csv")
    pts = [
        (i, k, y, x)
        for r in rows.itertuples()
        for i, k, y, x, _ in _cell_centroids((str(env / r.mask), r.id, 64, 5))
    ]
    assert pts
    path = env / "centroids.csv"
    pd.DataFrame(pts, columns=["id", "layer", "y", "x"]).to_csv(path, index=False)
    try:
        cfg = make_cfg(env, "tb_cu", **{"data.sampling.class_uniform": 0.5})
        check_run(fit(cfg, 0))
    finally:
        path.unlink()


def test_eval_cache_follows_label_fingerprint(env):
    import rasterio

    cfg = make_cfg(env, "tb_fp", **{"data.fingerprint": "true"})
    run = fit(cfg, 0)
    out = evaluate_layers(cfg, 0, split="val", workers=1, device="cpu")
    first = out["settings"]["labels"]
    assert len(first) == 16
    assert evaluate_layers(cfg, 0, split="val", workers=1, device="cpu") == out  # cached
    val = pd.read_csv(env / "manifest.csv").query("split == 'val'")
    path = env / val["mask"].iloc[0]
    with rasterio.open(path) as src:
        stack = src.read()
        profile = src.profile
    assert stack.shape[0] == 5 and stack.dtype == "uint8"
    original = stack.copy()
    stack[1] = (stack[1] + 1) % 2
    try:
        with rasterio.open(path, "w", **profile) as dst:
            dst.write(stack)
        changed = evaluate_layers(cfg, 0, split="val", workers=1, device="cpu")
        assert changed["settings"]["labels"] != first
        assert json.loads((run / "eval_val_best.json").read_text()) == changed
    finally:
        with rasterio.open(path, "w", **profile) as dst:
            dst.write(original)


def test_predict_target_restricts_to_ids_and_matches_saved_predictions(env):
    cfg = make_cfg(env, "tb_predict")
    cfg.eval.targets.synth = {
        "data": "nl",
        "split": "val",
        "overrides": [
            f"data.root={env.as_posix()}",
            "data.manifest=manifest.csv",
            "data.gsd_m=0.32",
        ],
    }
    fit(cfg, 0)
    evaluate_layers(cfg, 0, target="synth", workers=1, device="cpu", save_pred=True)
    saved = np.load(run_dir(cfg, 0) / "pred_synth_best.npz")
    val = pd.read_csv(env / "manifest.csv").query("split == 'val'")
    tile = str(val["id"].iloc[1])
    out = predict_target(cfg, 0, "synth", ids=[tile], device="cpu")
    assert list(out) == [tile]
    pred = out[tile]
    assert pred.dtype == bool and pred.shape == (5, 128, 128)
    stored = np.unpackbits(saved[tile], count=pred.size).reshape(pred.shape).astype(bool)
    assert np.array_equal(pred, stored)
    assert set(predict_target(cfg, 0, "synth", device="cpu")) == set(val["id"].astype(str))
