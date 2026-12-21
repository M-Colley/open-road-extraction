"""E-B5 zero-shot baseline (orx.zeroshot). The model is replaced by fakes in every test."""

import json
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import rasterio
import torch
from omegaconf import OmegaConf

from orx import ablate, zeroshot
from orx import layer_metrics as lm
from orx.cli import build_parser

pytestmark = pytest.mark.filterwarnings("ignore::rasterio.errors.NotGeoreferencedWarning")


def write_labels(path, stack):
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=stack.shape[1],
        width=stack.shape[2],
        count=stack.shape[0],
        dtype="uint8",
    ) as dst:
        dst.write(stack)
    return path


# ---------------------------------------------------------------- windows


def covers_once(h, w, size):
    count = np.zeros((h, w), int)
    for y, x, wh, ww in zeroshot.windows(h, w, size):
        count[y : y + wh, x : x + ww] += 1
    return (count == 1).all()


def test_windows_tile_1920_into_four_960_blocks():
    got = zeroshot.windows(1920, 1920, 960)
    assert got == [(0, 0, 960, 960), (0, 960, 960, 960), (960, 0, 960, 960), (960, 960, 960, 960)]
    assert covers_once(1920, 1920, 960)


def test_windows_small_image_is_one_window():
    assert zeroshot.windows(512, 512, 960) == [(0, 0, 512, 512)]


def test_windows_remainder_windows_are_smaller_and_cover_once():
    got = zeroshot.windows(1000, 1500, 960)
    assert len(got) == 4
    assert (960, 960, 40, 540) in got
    assert all(wh <= 960 and ww <= 960 for _, _, wh, ww in got)
    assert covers_once(1000, 1500, 960)


# ---------------------------------------------------------------- predict_tile


class RuleModel:
    """Layer k is on where red > 60 + 100 t + 10 k."""

    def __init__(self):
        self.calls = []

    def predict(self, img, thresholds):
        self.calls.append((img.shape, img.dtype, img.flags["C_CONTIGUOUS"]))
        return {
            t: np.stack([img[..., 0] > 60 + 100 * t + 10 * k for k in range(6)]) for t in thresholds
        }


def test_predict_tile_equals_the_rule_on_the_whole_image():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (3, 1920, 1920), dtype=np.uint8)
    model = RuleModel()
    thresholds = [0.5, 0.3]
    out = zeroshot.predict_tile(model, img, 960, thresholds)
    assert set(out) == set(thresholds)
    assert len(model.calls) == 4
    assert all(c == ((960, 960, 3), np.uint8, True) for c in model.calls)
    whole = RuleModel().predict(img.transpose(1, 2, 0), thresholds)
    for t in thresholds:
        assert out[t].shape == (6, 1920, 1920) and out[t].dtype == bool
        assert np.array_equal(out[t], whole[t])


def test_predict_tile_handles_remainder_windows():
    rng = np.random.default_rng(1)
    img = rng.integers(0, 256, (3, 100, 150), dtype=np.uint8)
    out = zeroshot.predict_tile(RuleModel(), img, 64, [0.5])
    assert np.array_equal(out[0.5], RuleModel().predict(img.transpose(1, 2, 0), [0.5])[0.5])


# ---------------------------------------------------------------- Sam3.predict


class FakeSam:
    """Instances per prompt k: prompt 0 has scores 0.35, 0.6, 0.9 on rows 0, 1, 2; prompt 1 has
    none; the others have one instance of score 0.2."""

    def __init__(self, h, w):
        self.h, self.w = h, w
        self.vision_calls = 0
        self.model_calls = 0
        self.post_thresholds = []
        self.post_kwargs = []
        self.state = {}
        self.pixels_dtype = None

    # processor
    def __call__(self, images, return_tensors):
        assert images.shape[-1] == 3 and return_tensors == "pt"
        return SimpleNamespace(pixel_values=torch.zeros(1, 3, 8, 8))

    def post_process_instance_segmentation(self, res, threshold, mask_threshold, target_sizes):
        self.post_thresholds.append(threshold)
        self.post_kwargs.append((mask_threshold, target_sizes))
        k, h, w = self.state["k"], self.h, self.w
        assert res.pred_logits.dtype == torch.float32
        if k == 0:
            scores = torch.tensor([0.35, 0.6, 0.9])
            masks = torch.zeros(3, h, w, dtype=torch.bool)
            for i in range(3):
                masks[i, i] = True
        elif k == 1:
            scores, masks = torch.zeros(0), torch.zeros(0, h, w, dtype=torch.bool)
        else:
            scores, masks = torch.tensor([0.2]), torch.ones(1, h, w, dtype=torch.bool)
        keep = scores > threshold
        return [{"scores": scores[keep], "masks": masks[keep]}]

    # model
    def get_vision_features(self, pixel_values):
        self.vision_calls += 1
        self.pixels_dtype = pixel_values.dtype
        return torch.zeros(1, 4)

    def forward(self, vision_embeds, input_ids, attention_mask):
        self.model_calls += 1
        self.state["k"] = int(input_ids[0, 0])
        return SimpleNamespace(
            pred_logits=torch.zeros(1, 2),
            pred_masks=torch.zeros(1, 2, 4, 4),
            presence_logits=torch.zeros(1, 1),
        )


def make_sam3(h, w):
    fake = FakeSam(h, w)
    s = object.__new__(zeroshot.Sam3)
    s.torch = torch
    s.device = torch.device("cpu")
    s.dtype = torch.float32
    s.text = [
        SimpleNamespace(
            input_ids=torch.full((1, 3), k, dtype=torch.long),
            attention_mask=torch.ones(1, 3, dtype=torch.long),
        )
        for k in range(6)
    ]
    s.mask_threshold = 0.5
    s.processor = fake

    class Model:
        get_vision_features = staticmethod(fake.get_vision_features)

        def __call__(self, **kw):
            return fake.forward(**kw)

    s.model = Model()
    return s, fake


def test_sam3_predict_unions_instances_above_each_threshold():
    h, w = 6, 5
    s, fake = make_sam3(h, w)
    img = np.zeros((h, w, 3), np.uint8)
    out = s.predict(img, [0.5, 0.3])
    assert set(out) == {0.5, 0.3}
    for t in out:
        assert out[t].shape == (6, h, w) and out[t].dtype == bool
    rows = lambda layer: np.flatnonzero(layer.any(1)).tolist()  # noqa: E731
    assert rows(out[0.5][0]) == [1, 2]
    assert rows(out[0.3][0]) == [0, 1, 2]
    assert out[0.5][0][1].all() and not out[0.5][0][0].any()
    for t in out:
        assert not out[t][1].any()  # no instances
        assert not out[t][2:].any()  # score 0.2 is below both thresholds
    assert fake.post_thresholds == [0.3] * 6
    assert all(kw == (0.5, [(h, w)]) for kw in fake.post_kwargs)
    assert fake.vision_calls == 1 and fake.model_calls == 6


def test_sam3_predict_runs_vision_once_per_window():
    s, fake = make_sam3(4, 4)
    zeroshot.predict_tile(s, np.zeros((3, 8, 8), np.uint8), 4, [0.5])
    assert fake.vision_calls == 4
    assert fake.model_calls == 24


# ---------------------------------------------------------------- tile metrics


def hand_task(tmp_path):
    t = np.zeros((5, 16, 16), np.uint8)
    t[0] = 1
    t[1, 0:4] = 1  # marking positive rows 0 to 3
    t[2, 4:6] = 1  # rows 4 and 5
    t[3, 8:10] = 255  # unknown rows 8 and 9
    t[4, 0] = 255  # unknown arrow on a positive row stays positive
    path = write_labels(tmp_path / "a.tif", t)
    pred = np.zeros((5, 16, 16), bool)
    pred[0] = True
    pred[1, 1:3] = True
    marking = np.zeros((16, 16), bool)
    marking[2:10] = True
    return {
        "id": "a",
        "mask": str(path),
        "pred": np.packbits(pred),
        "shape": pred.shape,
        "marking": np.packbits(marking),
    }


def test_tile_metrics_counts_marking_pixels_by_hand(tmp_path):
    row = zeroshot.tile_metrics(hand_task(tmp_path))
    # positive: rows 0 to 5 (96 px). Unknown: rows 8 and 9. Valid: 14 rows = 224 px.
    # Prediction rows 2 to 9: tp = rows 2 to 5, fp = rows 6 and 7, rows 8 and 9 are unknown.
    # fn = rows 0 and 1.
    assert row["marking_tp"] == 64
    assert row["marking_fp"] == 32
    assert row["marking_fn"] == 32
    assert row["marking_valid"] == 224


def test_tile_metrics_layer_columns_equal_layer_tile_metrics(tmp_path):
    task = hand_task(tmp_path)
    row = zeroshot.tile_metrics(task)
    base = lm.layer_tile_metrics(task)
    assert {k: row[k] for k in base} == base
    assert set(row) - set(base) == set(zeroshot.MARKING_COLS)


# ---------------------------------------------------------------- marking_summary


def test_marking_summary_pooled_and_tile_mean():
    df = pd.DataFrame(
        {
            "marking_tp": [1, 0, 6],
            "marking_fp": [1, 0, 0],
            "marking_fn": [0, 0, 2],
        }
    )
    s = zeroshot.marking_summary(df)
    assert s["pooled_iou"] == pytest.approx(7 / 10)
    assert s["mean_tile_iou"] == pytest.approx((0.5 + 0.75) / 2)
    assert s["tiles"] == 2


def test_marking_summary_without_positives_is_nan():
    s = zeroshot.marking_summary(
        pd.DataFrame({"marking_tp": [0], "marking_fp": [0], "marking_fn": [0]})
    )
    assert np.isnan(s["pooled_iou"]) and np.isnan(s["mean_tile_iou"]) and s["tiles"] == 0


# ---------------------------------------------------------------- evaluate_target


class RedModel:
    """Layer 0 and the marking prompt are on where red > 128."""

    def predict(self, img, thresholds):
        on = img[..., 0] > 128
        p = np.zeros((6, *on.shape), bool)
        p[0] = p[5] = on
        return {t: p.copy() for t in thresholds}


def zs_matrix(**kw):
    z = {
        "checkpoint": "fake/sam3",
        "revision": "abc",
        "prompts": {n: n for n in lm.LAYERS},
        "marking_prompt": "road marking",
        "mask_threshold": 0.5,
        "window": 32,
        "runs": {"b5_sam3": 0.5, "b5_sam3_t03": 0.3},
        "base": "b_layers_real",
        "targets": ["test"],
        "workers": 1,
    }
    z.update(kw)
    return OmegaConf.create(
        {
            "name": "e_b5",
            "zeroshot": z,
            "report": {"arms": {"SAM 3": "b5_sam3", "SAM 3 at 0.3": "b5_sam3_t03"}},
        }
    )


@pytest.fixture
def env(tmp_path, monkeypatch):
    import orx.config
    import orx.data.layer_dataset as ld
    import orx.evaluate
    import orx.report

    t = np.zeros((5, 64, 64), np.uint8)
    t[0] = 1
    t[1, 0:8] = 1  # 512 marking pixels
    for name in ("a", "b"):
        write_labels(tmp_path / f"{name}.tif", t)
    rows = pd.DataFrame({"id": ["b", "a"], "image": ["b.png", "a.png"], "mask": ["b.tif", "a.tif"]})
    monkeypatch.setattr(orx.config, "load_config", lambda exp: OmegaConf.create({}))
    monkeypatch.setattr(
        orx.evaluate, "target_config", lambda cfg, target: (OmegaConf.create({"data": {}}), "test")
    )
    ds = SimpleNamespace(rows=rows, root=tmp_path)
    monkeypatch.setattr(ld, "split_dataset", lambda cfg, split, scale=1.0: ds)

    def read_rgb(path):
        red = 200 if path.name == "a.png" else 0
        img = np.zeros((3, 64, 64), np.uint8)
        img[0] = red
        return img

    monkeypatch.setattr(ld, "read_rgb", read_rgb)
    monkeypatch.setattr(
        orx.report, "results_run_dir", lambda n, s: tmp_path / "res" / n / f"seed{s}"
    )
    monkeypatch.setattr(orx.report, "run_name", lambda exp: exp)
    # a process pool pays the import of orx in every worker (about 10 s on Windows)
    monkeypatch.setattr(zeroshot, "ProcessPoolExecutor", ThreadPoolExecutor)
    return tmp_path


class Loader:
    def __init__(self, model=None):
        self.n = 0
        self.model = model or RedModel()

    def __call__(self):
        self.n += 1
        return self.model


def test_evaluate_target_writes_tiles_and_summary(env):
    load = Loader()
    m = zs_matrix()
    out = zeroshot.evaluate_target(m, "test", load)
    assert set(out) == {"b5_sam3", "b5_sam3_t03"} and load.n == 1
    for name, thr in (("b5_sam3", 0.5), ("b5_sam3_t03", 0.3)):
        d = env / "res" / name / "seed0"
        df = pd.read_csv(d / "eval_test_best_tiles.csv")
        assert len(df) == 2 and df["id"].tolist() == ["a", "b"]
        assert set(zeroshot.MARKING_COLS) <= set(df.columns)
        a, b = df.iloc[0], df.iloc[1]
        assert (a.marking_tp, a.marking_fp, a.marking_fn) == (512, 4096 - 512, 0)
        assert (b.marking_tp, b.marking_fp, b.marking_fn) == (0, 0, 512)
        js = json.loads((d / "eval_test_best.json").read_text())
        assert js["settings"]["score_threshold"] == thr
        assert js["marking"]["tiles"] == 2
        assert js["marking"]["pooled_iou"] == pytest.approx(512 / (512 + 3584 + 512))
        assert "seconds" in js and js["name"] == name


def test_evaluate_target_caches_and_recomputes(env):
    m = zs_matrix()
    first = zeroshot.evaluate_target(m, "test", Loader())

    def no_load():
        raise AssertionError("model loaded")

    again = zeroshot.evaluate_target(m, "test", no_load)
    for n in first:
        assert again[n]["settings"] == first[n]["settings"]
        assert again[n]["seconds"] == first[n]["seconds"]
    load = Loader()
    zeroshot.evaluate_target(m, "test", load, force=True)
    assert load.n == 1
    load = Loader()
    zeroshot.evaluate_target(zs_matrix(mask_threshold=0.4), "test", load)
    assert load.n == 1
    load = Loader()
    zeroshot.evaluate_target(zs_matrix(window=16), "test", load)
    assert load.n == 1


# ---------------------------------------------------------------- run and tables


def test_run_loads_the_model_once_for_all_targets(monkeypatch):
    made = []

    class Counting:
        def __init__(self, c, device=None):
            made.append(device)

    def fake_eval(m, target, load, force=False):
        load()
        load()
        return {"t": target, "force": force}

    monkeypatch.setattr(zeroshot, "Sam3", Counting)
    monkeypatch.setattr(zeroshot, "evaluate_target", fake_eval)
    m = zs_matrix(targets=["test", "t1_nl", "t1_ch"])
    out = zeroshot.run(m, force=True, device="cpu")
    assert made == ["cpu"]
    assert list(out) == ["test", "t1_nl", "t1_ch"]
    assert out["t1_ch"] == {"t": "t1_ch", "force": True}


def test_run_does_not_load_when_every_target_is_cached(monkeypatch):
    monkeypatch.setattr(
        zeroshot, "Sam3", lambda *a, **k: (_ for _ in ()).throw(AssertionError("loaded"))
    )
    monkeypatch.setattr(zeroshot, "evaluate_target", lambda m, t, load, force: {"t": t})
    assert list(zeroshot.run(zs_matrix(targets=["a", "b"]))) == ["a", "b"]


def test_tables_lists_the_arms_and_targets(env):
    m = zs_matrix()
    zeroshot.evaluate_target(m, "test", Loader())
    out = zeroshot.tables(m)
    assert list(out) == ["e_b5: marking prompt"]
    text = out["e_b5: marking prompt"]
    assert "SAM 3 at 0.3" in text and "SAM 3 |" in text
    assert "test" in text and "0.3" in text and "0.5" in text


def test_tables_without_outputs_is_empty(env):
    assert zeroshot.tables(zs_matrix()) == {}


def test_report_fills_the_marked_table_and_keeps_other_text(env):
    m = zs_matrix()
    zeroshot.evaluate_target(m, "test", Loader())
    doc = env / "report.md"
    head = "# x\n<!-- table: e_b5: marking prompt -->\n"
    doc.write_text(head + "old\n<!-- /table -->\nend\n", encoding="utf-8")
    zeroshot.report(m, doc)
    text = doc.read_text(encoding="utf-8")
    assert text.startswith(head) and text.endswith("<!-- /table -->\nend\n")
    assert "STALE" not in text and "SAM 3 at 0.3" in text


# ---------------------------------------------------------------- orx.ablate, orx.cli, orx.report


def test_zeroshot_stage_follows_eval():
    assert "zeroshot" in ablate.STAGES
    assert ablate.STAGES.index("zeroshot") > ablate.STAGES.index("eval")


def test_cli_accepts_the_zeroshot_stage():
    a = build_parser().parse_args(["ablate", "--matrix", "e_b5", "--stage", "zeroshot"])
    assert a.stage == "zeroshot"


def test_ablate_runs_and_reports_the_zeroshot_stage(monkeypatch):
    import orx.zeroshot

    m = OmegaConf.create({"name": "x", "zeroshot": {"a": 1}})
    calls = []
    monkeypatch.setattr(ablate, "load_matrix", lambda name: m)
    monkeypatch.setattr(ablate, "runs", lambda m: [])
    monkeypatch.setattr(ablate, "free_cuda_memory", lambda: None)
    monkeypatch.setattr(orx.zeroshot, "run", lambda m, device=None: calls.append(device))
    assert ablate.run("x", stages=("zeroshot",), device="cpu") == []
    assert calls == ["cpu"]

    def boom(m, device=None):
        raise RuntimeError("boom")

    monkeypatch.setattr(orx.zeroshot, "run", boom)
    assert ablate.run("x", stages=("zeroshot",)) == ["zeroshot"]


def test_ablate_skips_zeroshot_without_section(monkeypatch):
    import orx.zeroshot

    m = OmegaConf.create({"name": "x"})
    monkeypatch.setattr(ablate, "load_matrix", lambda name: m)
    monkeypatch.setattr(ablate, "runs", lambda m: [])
    monkeypatch.setattr(orx.zeroshot, "run", lambda *a, **k: pytest.fail("must not run"))
    assert ablate.run("x", stages=("zeroshot",)) == []


def test_train_and_eval_skip_zeroshot_experiments(monkeypatch):
    import orx.evaluate
    import orx.train

    m = OmegaConf.create(
        {"name": "x", "experiments": ["z", "a"], "seeds": [0], "eval_targets": ["t"]}
    )
    cfgs = {
        "z": OmegaConf.create({"name": "z", "zeroshot": True, "eval": {"targets": {}}}),
        "a": OmegaConf.create({"name": "a", "eval": {"targets": {"t": {}}}}),
    }
    fit_calls, eval_calls = [], []
    monkeypatch.setattr(ablate, "load_matrix", lambda name: m)
    monkeypatch.setattr(ablate, "load_config", lambda exp: cfgs[exp])
    monkeypatch.setattr(ablate, "free_cuda_memory", lambda: None)
    monkeypatch.setattr(ablate, "isolated", lambda fn, *args: fn(*args))
    monkeypatch.setattr(orx.train, "finished", lambda cfg, seed: False)
    monkeypatch.setattr(orx.train, "fit", lambda cfg, seed, **k: fit_calls.append(cfg.name))
    monkeypatch.setattr(
        orx.evaluate, "evaluate", lambda cfg, seed, **k: eval_calls.append(cfg.name)
    )
    assert ablate.run("x", stages=("train", "eval")) == []
    assert fit_calls == ["a"] and eval_calls == ["a"]


def test_report_run_fills_the_zeroshot_table_after_the_analysis(monkeypatch):
    import orx.analysis
    import orx.report

    calls = []
    m = OmegaConf.create({"name": "x", "report": {"kind": "track_b"}, "zeroshot": {"a": 1}})
    monkeypatch.setattr(orx.report, "load_matrix", lambda name: m)
    monkeypatch.setattr(orx.analysis, "run", lambda m: calls.append("analysis") or ("s", "t"))
    monkeypatch.setattr(zeroshot, "report", lambda m, doc=None: calls.append("zeroshot"))
    assert orx.report.run("x", copy=False) == ("s", "t")
    assert calls == ["analysis", "zeroshot"]


def test_report_run_without_zeroshot_section_skips_the_table(monkeypatch):
    import orx.analysis
    import orx.report

    m = OmegaConf.create({"name": "x", "report": {"kind": "track_b"}})
    monkeypatch.setattr(orx.report, "load_matrix", lambda name: m)
    monkeypatch.setattr(orx.analysis, "run", lambda m: ("s", "t"))
    monkeypatch.setattr(zeroshot, "report", lambda *a, **k: pytest.fail("must not run"))
    assert orx.report.run("x", copy=False) == ("s", "t")


# ---------------------------------------------------------------- real configs


def test_real_configs_describe_the_two_sam3_runs():
    from orx.config import load_config

    cfg = load_config("b5_sam3")
    assert cfg.zeroshot is True and cfg.name == "b5_sam3"
    m = ablate.load_matrix("e_b5")
    assert {k: float(v) for k, v in m.zeroshot.runs.items()} == {"b5_sam3": 0.5, "b5_sam3_t03": 0.3}
    assert list(m.zeroshot.prompts) == list(lm.LAYERS)
    p = zeroshot.prompts(m.zeroshot)
    assert len(p) == 6 and p[-1] == "road marking"
    assert p[:5] == [str(m.zeroshot.prompts[n]) for n in lm.LAYERS]


def test_t1_matrices_repeat_e_b5_on_the_gold_tiles():
    from orx.config import load_config
    from orx.evaluate import target_config

    base = ablate.load_matrix("e_b5")
    for name, target in (("e_b5_t1_nl", "t1_nl"), ("e_b5_t1_ch", "t1_ch")):
        m = ablate.load_matrix(name)
        assert m.name == name and m.report.kind == "t1"
        assert m.report.target == target and list(m.report.targets) == [target]
        assert list(m.zeroshot.targets) == ["t1_nl", "t1_ch"]
        assert list(m.eval_targets) == ["t1_nl", "t1_ch"]
        assert m.zeroshot.runs == base.zeroshot.runs
        assert m.report.arms == base.report.arms
        assert m.report.exploratory == base.report.exploratory
    cfg = load_config(base.zeroshot.base)
    assert [target_config(cfg, t)[1] for t in ("t1_nl", "t1_ch")] == ["nl", "ch"]
