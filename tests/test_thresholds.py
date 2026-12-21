"""The joined tables of `orx.thresholds` from small hand-written result files."""

import json

import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

from orx import thresholds

PHASE3 = {"kind": "test", "a": "B0+M5", "b": "B0", "ci_low": 0.01, "ci_high": 0.03}


def write_results(root, name, p_holm, r_rb=0.5, noninferior=1):
    """Chip-level and run-level tests of one Phase 3 matrix: one superiority test, one check."""
    rows = [
        {**PHASE3, "metric": "completeness", "test": "superiority", "mean_diff": 0.02},
        {**PHASE3, "metric": "correctness", "test": "noninferiority", "mean_diff": 0.01},
        {**PHASE3, "metric": "iou", "test": "superiority", "mean_diff": 0.5, "kind": "exploratory"},
    ]
    t = pd.DataFrame(rows).assign(p_holm=[p_holm, np.nan, np.nan])
    t["noninferior"] = [np.nan, noninferior, np.nan]
    (root / name).mkdir(parents=True, exist_ok=True)
    t.assign(r_rb=r_rb).to_csv(root / name / "comparisons.csv", index=False)
    t.to_csv(root / name / "seed_comparisons.csv", index=False)


@pytest.fixture
def results(tmp_path, monkeypatch):
    import orx.paths
    import orx.report

    for module in (orx.paths, orx.report):
        monkeypatch.setattr(module, "results_dir", lambda: tmp_path)
    monkeypatch.setattr(orx.report, "run_name", str)  # the experiments have no config file
    write_results(tmp_path, "x", p_holm=0.01)
    write_results(tmp_path, "x_tuned", p_holm=0.2, noninferior=0)
    return tmp_path


def matrix(**report):
    base = {"alpha": 0.05, "pairs": {"E-X": ["x", "x_tuned"]}, "arms": {}}
    return OmegaConf.create({"name": "tuned", "seeds": [0, 1], "report": base | report})


def test_outcome():
    t = pd.DataFrame(
        {
            "mean_diff": [0.1, -0.1, 0.1, 0.1, 0.1],
            "p_holm": [0.01, 0.01, 0.05, np.nan, np.nan],
            "test": ["superiority"] * 3 + ["noninferiority"] * 2,
            "noninferior": [np.nan] * 3 + [1, 0],
        }
    )
    assert list(thresholds.outcome(t, 0.05)) == ["higher", "lower", "none", "passes", "fails"]
    # The chip-level tests take the direction from the rank-biserial correlation.
    signs = thresholds.outcome(t.assign(r_rb=[-0.2, 0.2, 0, 0, 0]), 0.05)
    assert list(signs[:2]) == ["lower", "higher"]


def test_join_marks_changed_outcomes(results):
    t = thresholds.join(matrix())
    assert len(t) == 4  # two tests at two levels, without the exploratory comparison
    assert t["changed"].all()
    assert list(t["metric"][:2]) == ["Completeness", "Correctness"]
    assert list(t["outcome_default"][:2]) == ["higher", "passes"]
    assert list(t["outcome_tuned"][:2]) == ["none", "fails"]
    same = thresholds.join(matrix(pairs={"E-X": ["x", "x"]}))
    assert not same["changed"].any()


def test_join_raises_when_the_tests_differ(results):
    t = pd.read_csv(results / "x_tuned" / "comparisons.csv")
    t.iloc[1:].to_csv(results / "x_tuned" / "comparisons.csv", index=False)
    with pytest.raises(ValueError, match="different tests"):
        thresholds.join(matrix())


def test_load_tests_of_e_a1_adds_the_target(results):
    row = {"a": "osm", "b": "deepglobe", "target": "vegas", "mean_diff": -0.1, "p_holm": 0.001}
    row |= {"ci_low": -0.2, "ci_high": -0.05}
    pd.DataFrame([row]).to_csv(results / "x" / "seed_tests.csv", index=False)
    (results / "x" / "seed_comparisons.csv").unlink()
    t = thresholds.load_tests("x", "runs", 0.05)
    first = t.iloc[0]
    assert (first["comparison"], first["metric"]) == ("OSM vs DeepGlobe", "IoU, Vegas")
    assert first["outcome"] == "lower"


def test_tests_table(results):
    lines = thresholds.tests_table(thresholds.join(matrix())).splitlines()
    assert len(lines) == 4
    value = "0.020 [0.010, 0.030]"
    cells = [c.strip() for c in lines[2].strip("|").split("|")]
    assert cells[3:7] == [f"{value}\\*", value, f"{value}\\*", value]
    assert cells[-1] == "chips and runs"
    assert "Correctness (non-inferiority)" in lines[3] and "*" not in lines[3]


def test_report_fills_both_tables(results, tmp_path):
    for seed, (threshold, ckpt) in enumerate([(0.2, "best"), (0.4, "best"), (0.3, "last")]):
        run = results / "runs" / "r" / f"seed{seed % 2}"
        run.mkdir(parents=True, exist_ok=True)
        got = {"threshold": threshold, "iou_at_default": 0.1, "iou": 0.3, "curve": []}
        (run / f"threshold_val_{ckpt}.json").write_text(json.dumps(got))
    doc = tmp_path / "report.md"
    marks = [f"<!-- table: tuned: {t} -->\n<!-- /table -->\n" for t in ("tests", "thresholds")]
    doc.write_text("\n".join(marks), encoding="utf-8")
    arms = {"A": {"runs": ["r"]}, "A, last": {"runs": ["r"], "seeds": [0], "ckpt": "last"}}
    tests, runs = thresholds.report(matrix(arms=arms), doc)
    assert len(tests) == 4 and list(runs["threshold"]) == [0.2, 0.4, 0.3]
    text = doc.read_text(encoding="utf-8")
    half_f1 = "0.23 ± 0.00"  # 0.3 / 1.3
    cells = f"0.30 ± 0.14 | 0.20 to 0.40 | {half_f1} | 0.100 ± 0.000 | 0.300 ± 0.000"
    assert f"| A | 2 | {cells} |" in text
    assert "| A, last | 1 | 0.30 ± 0.00 | 0.30 to 0.30 |" in text
    assert "chips and runs" in text
    assert (results / "tuned" / "tests.csv").is_file()
