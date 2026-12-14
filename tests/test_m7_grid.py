import json
from itertools import product

import pandas as pd
import pytest
from omegaconf import OmegaConf

import orx.evaluate as ev
from orx import ablate, report

CUSTOM = {"spur_m": [8, 12], "gap_m": [10, 30], "angle_deg": [25, 35, 50]}
BEST = {"spur_m": 12.0, "gap_m": 30.0, "angle_deg": 35.0}


def fake_apls(p):
    """Deterministic score with a unique maximum at spur 12, gap 30, angle 35."""
    return (
        1.0
        - abs(p["spur_m"] - 12) / 100
        - abs(p["gap_m"] - 30) / 100
        - abs(p["angle_deg"] - 35) / 1000
    )


@pytest.fixture
def tune_env(tmp_path, monkeypatch):
    runs = tmp_path / "runs"
    calls = {"map": 0}
    monkeypatch.setattr(ev, "runs_dir", lambda: runs)
    monkeypatch.setattr(ev, "run_dir", lambda cfg, seed: runs / cfg.name / f"seed{seed}")
    monkeypatch.setattr(ev, "settings", lambda cfg: {"s": 1})
    monkeypatch.setattr(ev, "target_config", lambda cfg, target: (cfg, "val"))
    monkeypatch.setattr(ev, "cached_probs", lambda *a, **k: None)
    monkeypatch.setattr(ev, "tile_tasks", lambda *a, **k: [{"id": "t0"}, {"id": "t1"}])

    def fake_map(fn, tasks, workers):
        calls["map"] += 1
        return [[{"id": t["id"], **p, "apls": fake_apls(p)} for p in t["grid"]] for t in tasks]

    monkeypatch.setattr(ev, "_map", fake_map)
    return runs, calls, OmegaConf.create({"name": "exp"})


def test_custom_grid_and_name(tune_env):
    runs, _, cfg = tune_env
    params = ev.tune_graph(cfg, [0, 1], grid=CUSTOM, name="m7w", device="cpu")
    assert params == BEST | ev.GRAPH_FIXED
    d = runs / "exp"
    assert (d / "m7w_val_best_tiles.csv").is_file()
    assert not (d / "m7_val_best.json").exists()
    assert not (d / "m7_val_best_tiles.csv").exists()
    out = json.loads((d / "m7w_val_best.json").read_text())
    assert out["params"] == params
    assert len(out["grid_means"]) == 2 * 2 * 3
    assert out["apls_mean"] == pytest.approx(fake_apls(BEST))
    tiles = pd.read_csv(d / "m7w_val_best_tiles.csv")
    assert len(tiles) == 2 * 2 * 2 * 3 * 2  # seeds, tiles, grid points


@pytest.mark.parametrize(
    "grid",
    [
        {"spur_m": [5], "gap_m": [10]},
        {"spur_m": [5], "gap_m": [10], "angle_deg": [20], "extra": [1]},
        {"spur_m": [5], "gap_m": [10], "other": [20]},
    ],
)
def test_grid_keys_validated(tune_env, grid):
    _, calls, cfg = tune_env
    with pytest.raises(ValueError, match="thresholds"):
        ev.tune_graph(cfg, [0], grid=grid, device="cpu")
    assert calls["map"] == 0


def test_default_grid_key_and_cache(tune_env, monkeypatch):
    runs, calls, cfg = tune_env
    params = ev.tune_graph(cfg, [0], device="cpu")
    out = json.loads((runs / "exp" / "m7_val_best.json").read_text())
    expected = [
        dict(zip(ev.GRAPH_GRID, v, strict=True)) | ev.GRAPH_FIXED
        for v in product(*(tuple(float(x) for x in a) for a in ev.GRAPH_GRID.values()))
    ]
    assert len(expected) == 27
    assert out["key"]["grid"] == expected
    assert out["key"]["seeds"] == [0]
    assert out["params"] == params
    assert calls["map"] == 1

    def boom(*a, **k):
        raise AssertionError("_map called on a cached key")

    monkeypatch.setattr(ev, "_map", boom)
    assert ev.tune_graph(cfg, [0], device="cpu") == params
    with pytest.raises(AssertionError):  # other seeds change the key
        ev.tune_graph(cfg, [0, 1], device="cpu")


def test_cache_key_depends_on_grid(tune_env):
    _, calls, cfg = tune_env
    ev.tune_graph(cfg, [0], device="cpu")
    ev.tune_graph(cfg, [0], grid=CUSTOM, device="cpu")  # same name, other grid: recompute
    assert calls["map"] == 2


@pytest.fixture
def m7_stage(tmp_path, monkeypatch):
    calls = {"tune": [], "eval": []}
    monkeypatch.setattr(
        ablate,
        "load_config",
        lambda exp: OmegaConf.create({"name": exp, "eval": {"targets": {"t1": {}}, "graph": None}}),
    )
    monkeypatch.setattr(ablate, "free_cuda_memory", lambda: None)

    def tune(cfg, seeds, **kw):
        calls["tune"].append((cfg.name, list(seeds), kw))
        return {"spur_m": 5.0}

    def evaluate(cfg, seed, target=None, device=None, **kw):
        calls["eval"].append((cfg.name, seed, target, kw))

    monkeypatch.setattr(ev, "tune_graph", tune)
    monkeypatch.setattr(ev, "evaluate", evaluate)
    return tmp_path, calls


def write_m(path, **extra):
    m = {"experiments": ["a", "b"], "seeds": [0, 1], "m7": ["a"], **extra}
    path.write_text(OmegaConf.to_yaml(OmegaConf.create(m)))
    return path


def test_ablate_m7_tag_and_grid(m7_stage):
    tmp, calls = m7_stage
    path = write_m(tmp / "m.yaml", m7_tag="m7w", m7_grid=CUSTOM)
    assert ablate.run(path, stages=("m7",)) == []
    ((name, seeds, kw),) = calls["tune"]
    assert (name, seeds) == ("a", [0, 1])
    assert kw["name"] == "m7w"
    assert type(kw["grid"]) is dict
    assert all(type(v) is list for v in kw["grid"].values())
    assert kw["grid"] == CUSTOM
    assert len(calls["eval"]) == 2
    assert all(c[0] == "a" and c[3]["tag"] == "m7w" for c in calls["eval"])


def test_ablate_m7_defaults(m7_stage):
    tmp, calls = m7_stage
    assert ablate.run(write_m(tmp / "m.yaml"), stages=("m7",)) == []
    ((_, _, kw),) = calls["tune"]
    assert kw["grid"] is None
    assert kw["name"] == "m7"
    assert len(calls["eval"]) == 2
    assert all(c[3]["tag"] == "m7" for c in calls["eval"])


def test_collect_copies_m7w_files(tmp_path, monkeypatch):
    monkeypatch.setenv("ORX_ROOT", str(tmp_path / "repo"))
    monkeypatch.setenv("ORX_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setattr(report, "run_name", lambda exp: exp)
    exp_dir = tmp_path / "runs" / "r1"
    src = exp_dir / "seed0"
    src.mkdir(parents=True)
    (src / "done.json").write_text("{}")
    for f in ("m7_val_best.json", "m7w_val_best.json", "m7w_val_best_tiles.csv", "other.json"):
        (exp_dir / f).write_text("{}")
    m = OmegaConf.create({"experiments": ["r1"], "seeds": [0]})
    assert report.collect(m) == 1
    dst = report.results_run_dir("r1", 0).parent
    for f in ("m7_val_best.json", "m7w_val_best.json", "m7w_val_best_tiles.csv"):
        assert (dst / f).is_file()
    assert not (dst / "other.json").exists()
