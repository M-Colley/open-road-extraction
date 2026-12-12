"""Unit tests of orx.data.pseudo: thresholds and candidate rules on hand-sized rasters.

Most tests use a 60 x 60 grid at 1 m, so pixel counts equal metres. The teacher probability is
float64 so that comparisons against thresholds are exact.
"""

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import rasterio
from omegaconf import OmegaConf
from rasterio.transform import from_origin

from orx.data import pseudo
from orx.data.pseudo import IGNORE, new_target

N = 60
P = dict(
    tau_high=0.9,
    tau_low=0.25,
    gsd=1.0,
    half_width_m=1.0,
    ignore_factor=0,
    min_dist_m=3.0,
    min_len_m=10.0,
)


def empty(n=N):
    return np.zeros((n, n), np.uint8), np.zeros((n, n)), np.ones((n, n), bool)


def hseg(prob, row, c0, c1, p=0.95):
    prob[row, c0 : c1 + 1] = p


def test_tau_high_is_a_strict_lower_bound():
    base, prob, valid = empty()
    hseg(prob, 30, 10, 40, 0.9)
    out = new_target(prob, base, valid, **P)
    assert (out == 1).sum() == 0  # 0.9 is not above tau_high 0.9
    assert (out[30, 10:41] == IGNORE).all()  # but it is above tau_low
    out = new_target(prob, base, valid, **(P | {"tau_high": 0.89}))
    assert (out[29:32, 10:41] == 1).all()


def test_tau_low_is_a_strict_lower_bound():
    base, prob, valid = empty()
    prob[5, 5], prob[6, 6] = 0.25, 0.2500001
    out = new_target(prob, base, valid, **P)
    assert out[5, 5] == 0 and out[6, 6] == IGNORE


def test_added_road_has_the_label_half_width():
    base, prob, valid = empty()
    hseg(prob, 30, 10, 40)
    out = new_target(prob, base, valid, **P)
    col = out[:, 25]
    assert np.flatnonzero(col == 1).tolist() == [29, 30, 31]  # dist <= 1.0 m
    out = new_target(prob, base, valid, **(P | {"half_width_m": 2.0}))
    assert np.flatnonzero(out[:, 25] == 1).tolist() == [28, 29, 30, 31, 32]
    # the road ends one half width beyond the skeleton end
    assert out[30, 8] == 1 and out[30, 7] == 0


def test_min_dist_is_exclusive_at_the_boundary():
    base, prob, valid = empty()
    base[10, :] = 1
    hseg(prob, 13, 10, 50)  # 3.0 m from the OSM road: not far
    out = new_target(prob, base, valid, **P)
    assert (out == 1).sum() == base.sum()
    assert (out[13, 10:51] == IGNORE).all()  # still above tau_low and not road
    prob[13] = 0.0
    hseg(prob, 14, 10, 50)  # 4.0 m: candidate
    out = new_target(prob, base, valid, **P)
    assert (out[13:16, 10:51] == 1).all()
    assert out[12, 30] == 0
    assert (out[10, :] == 1).all()


def test_min_dist_in_metres_follows_gsd():
    base, prob, valid = empty()
    base[10, :] = 1
    hseg(prob, 14, 10, 50)  # 4 px
    near = new_target(prob, base, valid, **(P | {"gsd": 0.5}))  # 2 m < 3 m
    assert (near == 1).sum() == base.sum()
    far = new_target(prob, base, valid, **(P | {"gsd": 1.0}))
    assert (far == 1).sum() > base.sum()


def test_min_len_is_inclusive():
    base, prob, valid = empty()
    hseg(prob, 30, 10, 19)  # 10 px: 9 m skeleton
    out = new_target(prob, base, valid, **P)
    assert (out == 1).sum() == 0
    assert (out[30, 10:20] == IGNORE).all()
    prob[:] = 0.0
    hseg(prob, 30, 10, 20)  # 11 px: 10 m, equal to min_len_m
    out = new_target(prob, base, valid, **P)
    assert (out[29:32, 10:21] == 1).all()
    assert (new_target(prob, base, valid, **(P | {"min_len_m": 10.5})) == 1).sum() == 0


def test_min_len_sums_the_branches_of_a_component():
    base, prob, valid = empty()
    hseg(prob, 30, 20, 30)
    prob[25:36, 25] = 0.95  # a plus sign: four branches of 5 m
    assert (new_target(prob, base, valid, **(P | {"min_len_m": 19.0})) == 1).sum() > 0
    assert (new_target(prob, base, valid, **(P | {"min_len_m": 21.0})) == 1).sum() == 0


def test_only_long_components_are_added():
    base, prob, valid = empty()
    hseg(prob, 10, 5, 50)  # 45 m
    hseg(prob, 40, 5, 12)  # 7 m
    out = new_target(prob, base, valid, **P)
    assert (out[9:12, 5:51] == 1).all()
    assert (out[39:42, :] == 1).sum() == 0
    assert (out[40, 5:13] == IGNORE).all()


def test_wide_teacher_region_becomes_a_thin_road_with_ignore_edges():
    base, prob, valid = empty()
    prob[28:33, 10:51] = 0.95  # 5 px wide band
    out = new_target(prob, base, valid, **P)
    assert np.flatnonzero(out[:, 30] == 1).tolist() == [29, 30, 31]
    assert (out[28, 30], out[32, 30]) == (IGNORE, IGNORE)
    assert out[27, 30] == 0 and out[33, 30] == 0


def test_ignore_band_of_added_roads():
    base, prob, valid = empty()
    base[34, :] = 1  # OSM road 4 m below the candidate
    hseg(prob, 30, 10, 50)
    out = new_target(prob, base, valid, **(P | {"ignore_factor": 4.0}))
    col = out[:, 30]
    assert col[29:32].tolist() == [1, 1, 1]
    assert (col[[26, 27, 28, 32, 33]] == IGNORE).all()  # out to 4 m around the skeleton
    assert col[25] == 0
    assert col[34] == 1  # an OSM road pixel inside the band stays road
    plain = new_target(prob, base, valid, **P)
    assert col[26] == IGNORE and plain[26, 30] == 0


def test_ignore_band_stays_inside_valid_pixels_and_keeps_base_ignore():
    base, prob, valid = empty()
    base[20, 30] = IGNORE
    valid[27, :] = False
    hseg(prob, 30, 10, 50)
    out = new_target(prob, base, valid, **(P | {"ignore_factor": 3.0}))
    assert out[27, 30] == 0  # band not written where there is no imagery
    assert out[20, 30] == IGNORE
    assert out[28, 30] == IGNORE and out[33, 30] == IGNORE  # band out to 3 m
    assert out[26, 30] == 0


def test_added_road_overrides_base_ignore_but_not_in_invalid_pixels():
    base, prob, valid = empty()
    base[29, 20] = base[31, 21] = IGNORE
    valid[31, 21] = False
    hseg(prob, 30, 10, 40)
    out = new_target(prob, base, valid, **P)
    assert out[29, 20] == 1  # a valid ignore pixel on the new road becomes road
    assert out[31, 21] == IGNORE  # without imagery it stays ignore


def test_candidates_need_valid_imagery():
    base, prob, valid = empty()
    hseg(prob, 30, 10, 50)
    valid[:, 30:] = False  # leaves 20 m of candidate: above min_len, but cut at col 30
    out = new_target(prob, base, valid, **P)
    assert (out[29:32, 10:30] == 1).all()
    assert (out[:, 30:] == 1).sum() == 0
    assert (out[30, 30:41] == IGNORE).all()  # prob > tau_low is still ignored


def test_no_osm_road_means_every_pixel_is_far():
    base, prob, valid = empty()
    hseg(prob, 0, 0, 40)  # at the image border
    out = new_target(prob, base, valid, **P)
    assert (out[0:2, 0:41] == 1).all()


def test_input_label_is_not_modified():
    base, prob, valid = empty()
    base[5, :] = 1
    hseg(prob, 30, 10, 50)
    before = base.copy()
    new_target(prob, base, valid, **(P | {"ignore_factor": 2.0}))
    assert (base == before).all()


def test_output_contains_only_label_values():
    base, prob, valid = empty()
    base[5, :] = 1
    hseg(prob, 30, 10, 50)
    prob[45:50, 45:50] = 0.5
    out = new_target(prob, base, valid, **(P | {"ignore_factor": 2.0}))
    assert out.dtype == np.uint8 and set(np.unique(out)) == {0, 1, IGNORE}


# Files and the pool


def write_tif(path, arr):
    path.parent.mkdir(parents=True, exist_ok=True)
    profile = {
        "driver": "GTiff",
        "width": arr.shape[1],
        "height": arr.shape[0],
        "count": 1,
        "dtype": "uint8",
        "crs": "EPSG:32631",
        "transform": from_origin(0.0, float(arr.shape[0]), 1.0, 1.0),
    }
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(arr, 1)


def test_train_task_writes_target_atomically(tmp_path):
    base, prob, _ = empty()
    base[5, :] = 1
    hseg(prob, 30, 10, 50)
    fixed = base.copy()
    fixed[:, :3] = IGNORE  # no imagery in the first columns
    write_tif(tmp_path / "base.tif", base)
    write_tif(tmp_path / "fixed.tif", fixed)
    out = tmp_path / "out" / "c.tif"
    out.parent.mkdir()
    task = {
        "prob": (prob * 255).astype(np.uint8),
        "base": tmp_path / "base.tif",
        "fixed": tmp_path / "fixed.tif",
        "out": out,
        "tau": 0.9,
        "params": {k: v for k, v in P.items() if k != "tau_high"},
    }
    pseudo._train_task(task)
    assert [p.name for p in out.parent.iterdir()] == ["c.tif"]
    with rasterio.open(out) as f:
        got = f.read(1)
        assert f.crs.to_epsg() == 32631 and f.dtypes == ("uint8",)
    valid = fixed != IGNORE
    want = new_target((prob * 255).astype(np.uint8) / 255.0, base, valid, **P)
    assert (got == want).all()
    assert (got[29:32, 10:51] == 1).all()


def test_val_task_counts_per_tau(tmp_path):
    base, prob, _ = empty()
    human = np.zeros((N, N), np.uint8)
    human[30, 10:51] = 1
    hseg(prob, 30, 10, 50, 0.7)
    for name, arr in (("base", base), ("fixed", base), ("human", human)):
        write_tif(tmp_path / f"{name}.tif", arr)
    task = {
        "id": "c",
        "prob": (prob * 255).astype(np.uint8),
        "base": tmp_path / "base.tif",
        "fixed": tmp_path / "fixed.tif",
        "human": tmp_path / "human.tif",
        "taus": [0.5, 0.9],
        "tol_px": 2.0,
        "params": {k: v for k, v in P.items() if k != "tau_high"},
    }
    rows = {r["tau_high"]: r for r in pseudo._val_task(task)}
    assert rows[0.5]["ext_len"] > 0 and rows[0.5]["ext_matched"] == rows[0.5]["ext_len"]
    assert rows[0.5]["ref_matched"] == rows[0.5]["ref_len"] == 41
    assert rows[0.9]["ext_len"] == 0 and rows[0.9]["ref_matched"] == 0  # 0.7 is below 0.9
    assert rows[0.5]["id"] == "c"


def test_pool_map_serial_and_parallel(monkeypatch):
    monkeypatch.setattr(pseudo, "ProcessPoolExecutor", lambda n: ThreadPoolExecutor(2))
    assert pseudo._pool_map(abs, [-1, -2, 3], workers=4) == [1, 2, 3]  # few tasks: serial
    tasks = list(range(-20, 0))
    assert pseudo._pool_map(abs, tasks, workers=4) == [abs(t) for t in tasks]
    assert pseudo._pool_map(abs, tasks, workers=1) == [abs(t) for t in tasks]


# The full step with a stubbed teacher


class Env:
    """Two training chips and one validation chip with a stubbed teacher and its probabilities."""

    def __init__(self, tmp_path, monkeypatch, base_set="osm_now_fixed"):
        self.root = tmp_path / "data" / "track_a"
        self.trun = tmp_path / "runs" / "teacher" / "seed0"
        self.trun.mkdir(parents=True)
        (self.trun / "done.json").write_text("{}")
        (self.trun / "run.json").write_text('{"config_hash": "abc"}')
        self.base_set = base_set
        self.cfg = OmegaConf.create(
            {
                "pseudo": {
                    "teacher": "teacher",
                    "tau_low": 0.25,
                    "tau_high": [0.5, 0.9],
                    "min_dist_m": 3.0,
                    "min_len_m": 10.0,
                },
                "data": {
                    "root": str(self.root),
                    "label_train": base_set,
                    "gsd_m": 1.0,
                    "labels": {"half_width_m": 1.0, "ignore_factor": 2.0},
                },
                "eval": {"relaxed_tol_m": 2.0},
            }
        )
        base = np.zeros((N, N), np.uint8)
        base[5, :] = 1
        human = np.zeros((N, N), np.uint8)
        human[40, 5:55] = 1
        prob = np.zeros((N, N))
        hseg(prob, 40, 5, 54, 0.7)
        self.prob = (prob * 255).astype(np.uint8)
        for cid in ("t1", "t2", "v1"):
            for kind in (base_set, "osm_now_fixed"):
                write_tif(self.root / "labels" / kind / f"{cid}.tif", base)
        write_tif(self.root / "masks" / "v1.tif", human)
        rows = {
            "train": pd.DataFrame({"id": ["t1", "t2"], "mask": ["x", "x"]}),
            "val": pd.DataFrame({"id": ["v1"], "mask": ["masks/v1.tif"]}),
        }
        self.calls = []
        monkeypatch.setattr("orx.config.load_config", lambda name: SimpleNamespace(name=name))
        monkeypatch.setattr("orx.train.run_dir", lambda cfg, seed: self.trun)
        monkeypatch.setattr("orx.envinfo.free_cuda_memory", lambda: None)
        monkeypatch.setattr("orx.evaluate.settings", lambda cfg: {})
        monkeypatch.setattr("orx.evaluate.target_config", lambda cfg, t: (cfg, "val"))
        monkeypatch.setattr(
            "orx.data.dataset.split_dataset",
            lambda cfg, split, train: SimpleNamespace(rows=rows[split]),
        )

        def probs(run, stem, data_cfg, split, ckpt, s, force, dev):
            self.calls.append(stem)
            ids = {"val_best": ["v1"], "train_best": ["t1", "t2"]}[stem]
            return {i: self.prob for i in ids}

        monkeypatch.setattr("orx.evaluate.cached_probs", probs)

    def out(self, cid):
        path = self.root / "labels" / "pseudo_teacher_seed0" / f"{cid}.tif"
        with rasterio.open(path) as f:
            return f.read(1)


@pytest.fixture
def env(tmp_path, monkeypatch):
    return Env(tmp_path, monkeypatch)


def test_pseudo_labels_picks_tau_by_validation_f1_and_writes_train_targets(env):
    name = pseudo.pseudo_labels(env.cfg, 0, workers=1)
    assert name == "pseudo_teacher_seed0"
    meta = pseudo_meta(env)
    assert meta["tau_high"] == 0.5  # 0.9 adds no road, so its completeness is zero
    table = {r["tau_high"]: r for r in meta["val_table"]}
    assert table[0.5]["relaxed_f1"] > 0.5
    assert table[0.9]["completeness"] == 0.0 and np.isnan(table[0.9]["relaxed_f1"])
    assert meta["base"] == "osm_now_fixed" and meta["teacher_config_hash"] == "abc"
    assert meta["params"]["ignore_factor"] == 0.0  # a fixed-width base gets no ignore band
    for cid in ("t1", "t2"):
        out = env.out(cid)
        assert (out[39:42, 5:55] == 1).all() and (out[5, :] == 1).all()
        assert (out[0:3, :] == 0).all() and out[37, 30] == 0
    assert not (env.root / "labels" / "pseudo_teacher_seed0" / "v1.tif").exists()


def pseudo_meta(env):
    import json

    return json.loads((env.root / "labels" / "pseudo_teacher_seed0" / "pseudo.json").read_text())


def test_pseudo_labels_noise_base_adds_ignore_band(tmp_path, monkeypatch):
    env = Env(tmp_path, monkeypatch, base_set="osm_now_noise")
    pseudo.pseudo_labels(env.cfg, 0, workers=1)
    assert pseudo_meta(env)["params"]["ignore_factor"] == 2.0
    out = env.out("t1")
    assert (out[39:42, 10:50] == 1).all()
    assert (out[[38, 42], 10:50] == IGNORE).all()  # band out to 2 m, from the 1 m road edge


def test_pseudo_labels_reuses_matching_outputs(env):
    pseudo.pseudo_labels(env.cfg, 0, workers=1)
    env.calls.clear()
    assert pseudo.pseudo_labels(env.cfg, 0, workers=1) == "pseudo_teacher_seed0"
    assert env.calls == []  # no inference the second time


def test_pseudo_labels_rebuilds_missing_outputs(env):
    pseudo.pseudo_labels(env.cfg, 0, workers=1)
    (env.root / "labels" / "pseudo_teacher_seed0" / "t2.tif").unlink()
    env.calls.clear()
    pseudo.pseudo_labels(env.cfg, 0, workers=1)
    assert env.calls == ["val_best", "train_best"]
    assert (env.out("t2")[39:42, 5:55] == 1).all()


def test_pseudo_labels_refuses_other_settings(env):
    pseudo.pseudo_labels(env.cfg, 0, workers=1)
    env.cfg.pseudo.tau_low = 0.3
    with pytest.raises(RuntimeError, match="other settings"):
        pseudo.pseudo_labels(env.cfg, 0, workers=1)


def test_pseudo_labels_requires_finished_teacher_and_osm_base(env, tmp_path):
    (env.trun / "done.json").unlink()
    with pytest.raises(RuntimeError, match="not finished"):
        pseudo.pseudo_labels(env.cfg, 0, workers=1)
    (env.trun / "done.json").write_text("{}")
    env.cfg.data.label_train = "human_fixed"
    with pytest.raises(ValueError, match="OSM label set"):
        pseudo.pseudo_labels(env.cfg, 0, workers=1)
