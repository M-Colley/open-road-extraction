import json

import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf
from scipy import stats as sps

from orx import report
from orx.ablate import load_matrix
from orx.paths import results_dir

SEEDS = [0, 1]
N_TILES = 30


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("ORX_ROOT", str(tmp_path / "repo"))
    monkeypatch.setenv("ORX_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setattr(report, "run_name", lambda exp: exp)
    return tmp_path


def write_eval(name, seed, target, tp, iou):
    d = report.results_run_dir(name, seed)
    d.mkdir(parents=True, exist_ok=True)
    tiles = pd.DataFrame(
        {"id": [f"t{i}" for i in range(len(tp))], "tp": tp, "fp": 10, "fn": 10, "tn": 100}
    )
    tiles.to_csv(d / f"eval_{target}_best_tiles.csv", index=False)
    summary = {
        "name": name,
        "seed": seed,
        "target": target,
        "split": "test",
        "ckpt": "best",
        "n_tiles": len(tp),
        "iou": iou,
        "tile_iou_mean": iou / 2,
    }
    (d / f"eval_{target}_best.json").write_text(json.dumps(summary))


def build_tree():
    """Group g1 (a1, a2) beats g2 (b1) on t1. g2 beats g1 on t2."""
    base = np.arange(N_TILES)
    for seed in SEEDS:
        runs = [
            ("a1", 0.6, 0.2, 80, 20),
            ("a2", 0.7, 0.3, 90, 30),
            ("b1", 0.3 + 0.1 * seed, 0.5 + 0.1 * seed, 30, 70),
        ]
        for name, iou_t1, iou_t2, off1, off2 in runs:
            write_eval(name, seed, "t1", base + off1 + seed, iou_t1)
            write_eval(name, seed, "t2", base + off2 + seed, iou_t2)


def matrix(path):
    m = {
        "experiments": ["a1", "a2", "b1"],
        "seeds": SEEDS,
        "report": {
            "ckpt": "best",
            "metrics": ["iou", "tile_iou_mean"],
            "groups": {"g1": ["a1", "a2"], "g2": ["b1"]},
            "targets": ["t1", "t2", "t3"],
            "tests": [{"a": "g1", "b": "g2", "targets": ["t1", "t2"]}],
            "alpha": 0.05,
            "seed": 0,
            "reference": {"iou": {"g1": {"t1": 0.425}}},
        },
    }
    path.write_text(OmegaConf.to_yaml(OmegaConf.create(m)))
    return path


def test_summary(env):
    build_tree()
    s = report.summary(load_matrix(matrix(env / "rep.yaml"))).set_index(["group", "target"])
    assert set(s.index) == {("g1", "t1"), ("g1", "t2"), ("g2", "t1"), ("g2", "t2")}
    row = s.loc[("g1", "t1")]
    assert row.n_runs == 4
    assert row.n_tiles == N_TILES
    assert row.iou_mean == pytest.approx(0.65)
    assert row.iou_sd == pytest.approx(np.std([0.6, 0.7, 0.6, 0.7], ddof=1))
    assert row.tile_iou_mean_mean == pytest.approx(0.325)
    assert row.reference_iou == 0.425
    g2 = s.loc[("g2", "t1")]
    assert g2.n_runs == 2
    assert g2.iou_mean == pytest.approx(0.35)
    assert np.isnan(g2.reference_iou)


def test_tests(env):
    build_tree()
    t = report.tests(load_matrix(matrix(env / "rep.yaml"))).set_index("target")
    assert list(t.index) == ["t1", "t2"]
    assert (t.n_tiles == N_TILES).all()
    assert (t.ci_low <= t.ci_high).all()
    assert (t.p_holm >= t.p).all()
    assert t.loc["t1", "r_rb"] > 0
    assert t.loc["t1", "mean_diff"] > 0
    assert bool(t.loc["t1", "supported"])
    assert t.loc["t2", "r_rb"] < 0
    assert not bool(t.loc["t2", "supported"])
    assert t.loc["t1", "ci_low"] > 0
    assert t.loc["t2", "ci_high"] < 0


def test_analyze_writes_tables(env):
    build_tree()
    s, t = report.run(matrix(env / "rep.yaml"), copy=False)
    out = results_dir() / "rep"
    assert pd.read_csv(out / "summary.csv").shape[0] == len(s) == 4
    assert pd.read_csv(out / "tests.csv").shape[0] == len(t) == 2
    assert {"p_holm", "supported", "ci_low", "ci_high"} <= set(t.columns)
    per_run = pd.read_csv(out / "runs.csv")
    assert len(per_run) == 3 * len(SEEDS) * 2  # runs x seeds x targets
    assert set(per_run.target) == {"t1", "t2"}


def test_tile_iou_zero_denominator():
    df = pd.DataFrame({"tp": [0, 5], "fp": [0, 5], "fn": [0, 0]})
    out = report.tile_iou(df)
    assert np.isnan(out[0])
    assert out[1] == 0.5


def test_collect_copies_and_concatenates(env):
    src = env / "runs" / "r1" / "seed0"
    for v, steps in enumerate([[0, 1], [2, 3]]):
        d = src / "logs" / f"version_{v}"
        d.mkdir(parents=True)
        pd.DataFrame({"step": steps, "loss": [1.0, 0.5]}).to_csv(d / "metrics.csv", index=False)
    names = ("done.json", "config.yaml", "run.json", "eval_x_best.json")
    names += ("threshold_val_best.json",)
    for f in names:
        (src / f).write_text("{}")
    (env / "runs" / "r1" / "seed1").mkdir(parents=True)  # no done.json
    m = OmegaConf.create({"experiments": ["r1"], "seeds": [0, 1]})
    assert report.collect(m) == 1
    dst = report.results_run_dir("r1", 0)
    for f in (*names, "metrics.csv"):
        assert (dst / f).is_file()
    metrics = pd.read_csv(dst / "metrics.csv")
    assert metrics.step.tolist() == [0, 1, 2, 3]
    assert metrics.session.tolist() == [0, 0, 1, 1]
    assert not report.results_run_dir("r1", 1).exists()


def test_tables_and_fill_report(env):
    build_tree()
    m = load_matrix(matrix(env / "rep.yaml"))
    s, t = report.summary(m), report.tests(m)
    bodies = report.tables(m, s, t)
    assert set(bodies) == {"rep: pooled IoU", "rep: secondary metrics", "rep: paired tests"}
    iou = bodies["rep: pooled IoU"].splitlines()
    assert iou[0].startswith("| Target | g1 paper | g1 ours | g1 runs | g2 paper")
    assert "Same order as paper" in iou[0]
    assert "| t1 | 0.425 | 0.650 ± 0.058 | 4 |" in iou[2]
    assert iou[-1].startswith("| t3 |")  # a target without evaluations keeps an empty row
    tests_rows = bodies["rep: paired tests"].splitlines()
    assert len(tests_rows) == 4
    assert tests_rows[2].endswith("| yes |") and tests_rows[3].endswith("| no |")
    doc = env / "report.md"
    doc.write_text(
        "# R\n\n<!-- table: rep: paired tests -->\nold\n<!-- /table -->\n"
        "<!-- table: other: x -->\nkeep\n<!-- /table -->\n",
        encoding="utf-8",
    )
    report.fill_report(m, s, t, doc)
    text = doc.read_text(encoding="utf-8")
    assert "old" not in text and "keep" in text
    assert bodies["rep: paired tests"] in text


def test_with_metrics_fills_missing_from_counts():
    skel = dict.fromkeys(
        ["ref_len", "ref_matched", "ext_len", "ext_matched", "skel_pred", "skel_pred_in_gt"], 1
    )
    tiles = pd.DataFrame([{"tp": 10, "fp": 10, "fn": 30, "tn": 0, "skel_gt": 1} | skel])
    tiles["skel_gt_in_pred"] = 1
    e = {"iou": 0.9}
    out = report.with_metrics(e, tiles, ["iou", "precision", "recall"])
    assert out["iou"] == 0.9  # the evaluation record wins
    assert out["precision"] == 0.5
    assert out["recall"] == 0.25
    assert report.with_metrics(e, tiles, ["iou"]) is e


def test_compute_table(tmp_path):
    assert report.compute_table(tmp_path / "missing.csv") is None
    csv = tmp_path / "compute.csv"
    pd.DataFrame(
        {
            "stage": ["a_train", "a_eval", "b_train", "b_m7"],
            "experiment": ["A", "A", "B", "B"],
            "device": ["gpu", "gpu", "gpu", "cpu"],
            "wall_s": [3600, 1800, 7200, 5400],
        }
    ).to_csv(csv, index=False)
    rows = report.compute_table(csv).splitlines()
    assert rows[0] == "| Experiment | Stages | GPU-hours | CPU hours |"
    assert rows[2:] == [
        "| A | 2 | 1.50 | 0.00 |",
        "| B | 2 | 2.00 | 1.50 |",
        "| Total | 4 | 3.50 | 1.50 |",
    ]


def test_seed_tests_compare_run_means(env):
    build_tree()
    m = load_matrix(matrix(env / "rep.yaml"))
    st = report.seed_tests(m).set_index("target")
    base = np.arange(N_TILES)

    def run_mean(off, seed):
        tp = base + off + seed
        return np.mean(tp / (tp + 20))

    a = [run_mean(off, s) for off in (80, 90) for s in SEEDS]
    b = [run_mean(30, s) for s in SEEDS]
    ref = sps.ttest_ind(a, b, equal_var=False)
    row = st.loc["t1"]
    assert (row.n_runs_a, row.n_runs_b, row.n_tiles) == (4, 2, N_TILES)
    assert row.t == pytest.approx(ref.statistic)
    assert row.p_holm >= row.p
    assert st.loc["t2", "mean_diff"] < 0
    assert not bool(st.loc["t2", "supported"])
    s, t = report.analyze(m)
    bodies = report.tables(m, s, t, report.seed_tests(m))
    body = next(v for k, v in bodies.items() if k.endswith(": seed-level tests"))
    assert "Supported at chip level" in body and "| 4 vs 2 |" in body
