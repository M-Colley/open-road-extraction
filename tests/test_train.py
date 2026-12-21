import copy
import hashlib
import json
import math
from pathlib import Path

import pandas as pd
import pytest
from omegaconf import OmegaConf

from orx.config import load_config
from orx.data.synth_roads import make_dataset
from orx.evaluate import evaluate
from orx.train import finished, fit, run_dir

OVERRIDES = [
    "train.max_steps=4",
    "train.val_every_steps=2",
    "data.crop=64",
    "train.batch_size=2",
    "eval.batch_size=2",
]


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    base = tmp_path_factory.mktemp("train")
    mp = pytest.MonkeyPatch()
    mp.setenv("ORX_RUNS_DIR", str(base / "runs"))
    root = base / "data"
    make_dataset(root, counts={"train": 4, "val": 2, "test": 2}, size=64)
    cfg = load_config("smoke", OVERRIDES)
    cfg.data.root = str(root)
    run = fit(cfg, 0)
    yield cfg, run
    mp.undo()


def test_fit_writes_artifacts(env):
    cfg, run = env
    assert run == run_dir(cfg, 0)
    assert (run / "done.json").is_file()
    assert (run / "checkpoints" / "best.ckpt").is_file()
    assert (run / "checkpoints" / "last.ckpt").is_file()
    done = json.loads((run / "done.json").read_text())
    assert done["global_step"] == 4
    assert done["max_steps"] == 4


def test_second_fit_skips(env):
    cfg, run = env
    before = (run / "done.json").stat().st_mtime_ns
    assert fit(cfg, 0) == run
    assert (run / "done.json").stat().st_mtime_ns == before


def test_changed_lr_raises(env):
    cfg, _ = env
    other = OmegaConf.merge(cfg, {"optim": {"lr": 0.123}})
    with pytest.raises(RuntimeError, match="different config"):
        fit(other, 0)


def test_evaluate_writes_csv(env):
    cfg, run = env
    s = evaluate(cfg, 0, split="test", device="cpu")
    assert s["n_tiles"] == 2
    assert s["split"] == "test"
    assert s["iou"] is None or math.isnan(s["iou"]) or 0.0 <= s["iou"] <= 1.0
    df = pd.read_csv(run / "eval_test_best_tiles.csv")
    assert len(df) == 2
    assert {"tp", "fp", "fn", "tn", "ref_len", "skel_gt"} <= set(df.columns)
    assert (run / "eval_test_best.json").is_file()


def test_evaluate_releases_module(env, monkeypatch):
    import weakref

    import orx.evaluate
    from orx.envinfo import free_cuda_memory

    cfg, _ = env
    refs = []
    real = orx.evaluate.load_module

    def spy(*args, **kw):
        module = real(*args, **kw)
        refs.append(weakref.ref(module))
        return module

    monkeypatch.setattr(orx.evaluate, "load_module", spy)
    evaluate(cfg, 0, split="val", device="cpu", force=True)
    free_cuda_memory()
    assert len(refs) == 1
    assert refs[0]() is None


def test_evaluate_target(env):
    cfg, run = env
    cfg = OmegaConf.merge(cfg, {})
    root = Path(cfg.data.root).as_posix()
    cfg.eval.targets = {
        "synth": {"data": "smoke", "split": "test", "overrides": [f"data.root={root}"]}
    }
    s = evaluate(cfg, 0, device="cpu", target="synth")
    assert s["target"] == "synth"
    assert s["split"] == "test"
    assert s["n_tiles"] == 2
    out = json.loads((run / "eval_synth_best.json").read_text())
    assert out["target"] == "synth"
    assert out["split"] == "test"
    df = pd.read_csv(run / "eval_synth_best_tiles.csv")
    assert len(df) == 2
    before = (run / "eval_synth_best.json").stat().st_mtime_ns
    evaluate(cfg, 0, device="cpu", target="synth")  # cached
    assert (run / "eval_synth_best.json").stat().st_mtime_ns == before


def test_fit_writes_manifest_and_hash(env):
    _, run = env
    text = (run / "manifest.csv").read_bytes()
    manifest = pd.read_csv(run / "manifest.csv")
    assert list(manifest.columns) == ["id", "image", "mask", "split"]
    assert len(manifest) == 8
    meta = json.loads((run / "run.json").read_text())
    assert meta["manifest_hash"] == hashlib.sha256(text).hexdigest()[:16]


def test_resumed_run_with_changed_manifest_raises(tmp_path, monkeypatch):
    monkeypatch.setenv("ORX_RUNS_DIR", str(tmp_path / "runs"))
    root = tmp_path / "data"
    make_dataset(root, counts={"train": 4, "val": 2, "test": 2}, size=64)
    cfg = load_config("smoke", OVERRIDES)
    cfg.data.root = str(root)
    fit(cfg, 0)
    make_dataset(root, counts={"train": 3, "val": 2, "test": 2}, size=64)  # drops a train row
    longer = load_config("smoke", [*OVERRIDES, "train.max_steps=8"])
    longer.data.root = str(root)
    with pytest.raises(RuntimeError, match="different manifest"):
        fit(longer, 0)
    assert json.loads((run_dir(cfg, 0) / "done.json").read_text())["max_steps"] == 4


def test_checkpoint_io_writes_beside_target(tmp_path, monkeypatch):
    import tempfile

    import torch

    from orx.train import LocalCheckpointIO

    # A missing temp directory makes any write through the system temp directory fail.
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "missing"))
    path = tmp_path / "checkpoints" / "last.ckpt"
    io = LocalCheckpointIO()
    io.save_checkpoint({"w": torch.ones(2)}, path)
    io.save_checkpoint({"w": torch.zeros(2)}, path)
    assert torch.equal(torch.load(path)["w"], torch.zeros(2))
    assert [p.name for p in path.parent.iterdir()] == ["last.ckpt"]


def _variant(cfg, name, **train):
    return OmegaConf.merge(cfg, {"name": name, "train": train})


def test_ema_checkpoint_keeps_current_weights(env):
    import torch

    cfg, _ = env
    run = fit(_variant(cfg, "smoke_ema", ema_decay=0.999), 0)
    assert (run / "done.json").is_file()
    ckpt = torch.load(run / "checkpoints" / "last.ckpt", map_location="cpu", weights_only=False)
    assert "current_model_state" in ckpt
    assert "state_dict" in ckpt


def test_init_from_loads_source_weights(env, monkeypatch):
    import torch

    from orx.train import RoadSegModule

    cfg, src_run = env
    calls = []
    real = RoadSegModule.load_state_dict

    def spy(self, state, *args, **kw):
        calls.append(state)
        return real(self, state, *args, **kw)

    monkeypatch.setattr(RoadSegModule, "load_state_dict", spy)
    init = {"exp": cfg.name, "ckpt": "best"}
    run = fit(_variant(cfg, "smoke_init", init_from=init), 0)
    assert (run / "done.json").is_file()
    assert len(calls) == 1
    src = torch.load(src_run / "checkpoints" / "best.ckpt", map_location="cpu", weights_only=False)
    assert calls[0].keys() == src["state_dict"].keys()
    for k, v in src["state_dict"].items():
        assert torch.equal(calls[0][k], v)


def test_init_from_missing_checkpoint_raises(env):
    cfg, _ = env
    init = {"exp": "does_not_exist", "ckpt": "best"}
    with pytest.raises(FileNotFoundError):
        fit(_variant(cfg, "smoke_init_missing", init_from=init), 0)


def test_finished(env):
    cfg, _ = env
    assert finished(cfg, 0)
    assert not finished(cfg, 7)  # no run
    longer = copy.deepcopy(cfg)
    longer.train.max_steps = cfg.train.max_steps + 1
    assert not finished(longer, 0)
    with pytest.raises(RuntimeError, match="different config"):
        finished(OmegaConf.merge(cfg, {"optim": {"lr": 0.123}}), 0)
