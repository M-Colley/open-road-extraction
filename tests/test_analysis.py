"""Tests for orx.analysis (Phase 3 analysis) and the report collection it relies on."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf
from scipy import stats as sps
from statsmodels.stats.multitest import multipletests

from orx import analysis, report
from orx.data.card import MARKER
from orx.metrics import summarize

N = 12
IDS = [f"c{i:02d}" for i in range(N)]
# Four zoom 15 blocks of three chips in two_arms AOIs.
CHIP_ROWS = [
    ("vegas", 1, 1),
    ("vegas", 1, 1),
    ("vegas", 1, 1),
    ("vegas", 2, 1),
    ("vegas", 2, 1),
    ("vegas", 2, 1),
    ("paris", 1, 1),
    ("paris", 1, 1),
    ("paris", 1, 1),
    ("paris", 2, 2),
    ("paris", 2, 2),
    ("paris", 2, 2),
]
COUNT_COLS = [
    "tp",
    "fp",
    "fn",
    "tn",
    "ref_len",
    "ref_matched",
    "ext_len",
    "ext_matched",
    "skel_pred",
    "skel_pred_in_gt",
    "skel_gt",
    "skel_gt_in_pred",
]


def make_df(ids=IDS, **kw) -> pd.DataFrame:
    """Tile counts. Defaults give IoU 0.5, completeness and correctness 0.5, clDice 0.5."""
    n = len(ids)
    d = dict(
        tp=5,
        fp=5,
        fn=0,
        tn=100,
        ref_len=100,
        ref_matched=50,
        ext_len=100,
        ext_matched=50,
        skel_pred=100,
        skel_pred_in_gt=50,
        skel_gt=100,
        skel_gt_in_pred=50,
    )
    d |= kw
    df = pd.DataFrame({k: np.broadcast_to(np.asarray(v), n) for k, v in d.items() if k != "apls"})
    df.insert(0, "id", list(ids))
    if "apls" in d:
        df["apls"] = np.broadcast_to(np.asarray(d["apls"], dtype=float), n)
    return df


def write_run(root, name, seed, target, df, tag=None, ckpt="best", json_only=False):
    """Write the tiles CSV and the pooled JSON of a run into the tmp results tree."""
    stem = f"{target}_{ckpt}" + (f"_{tag}" if tag else "")
    d = root / "runs" / name / f"seed{seed}"
    d.mkdir(parents=True, exist_ok=True)
    df.to_csv(d / f"eval_{stem}_tiles.csv", index=False)
    (d / f"eval_{stem}.json").write_text(json.dumps(summarize(df)))


def write_chips(root, ids=IDS):
    d = root / "data"
    d.mkdir(parents=True, exist_ok=True)
    rows = [(i, *CHIP_ROWS[k]) for k, i in enumerate(ids)]
    pd.DataFrame(rows, columns=["id", "aoi", "tile_x", "tile_y"]).to_csv(
        d / "chips.csv", index=False
    )


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setattr(analysis, "run_name", lambda exp: exp)
    monkeypatch.setattr(report, "results_dir", lambda: tmp_path)
    monkeypatch.setattr("orx.paths.results_dir", lambda: tmp_path)
    write_chips(tmp_path)
    return tmp_path


def matrix(**report_kw):
    r = {
        "kind": "phase3",
        "ckpt": "best",
        "targets": ["val", "test"],
        "target": "test",
        "select_on": "val",
        "arms": {"A": "exp_a", "B": "exp_b", "C": "exp_c"},
        "tests": [],
        "seed": 0,
        "n_resamples": 999,
        "alpha": 0.05,
    }
    r |= report_kw
    return OmegaConf.create(
        {"name": "t", "experiments": ["exp_a", "exp_b"], "seeds": [0, 1], "report": r}
    )


def arm_a_df(shift=0):
    """Arm A beats B on IoU, correctness, and APLS with distinct per-chip differences."""
    i = np.arange(N)
    return make_df(
        tp=6 + i + shift,
        ext_matched=51 + i + shift,
        apls=0.5 + 0.01 * (i + 1 + shift) * np.where(i % 4 == 3, -1, 1),
    )


def arm_b_df():
    return make_df(apls=0.5)


@pytest.fixture
def two_arms(root):
    for seed in (0, 1):
        write_run(root, "exp_a", seed, "test", arm_a_df())
        write_run(root, "exp_b", seed, "test", arm_b_df())
        write_run(root, "exp_a", seed, "val", arm_a_df())
        write_run(root, "exp_b", seed, "val", arm_b_df())
    return root


# 1. arm_chips


def test_arm_chips_averages_over_seeds_skipping_nan(root):
    # Chip c00: IoU 0.5 in seed 0 and 1.0 in seed 1. Chip c01: NaN in seed 1.
    s0 = make_df(tp=[5, 5], fp=[5, 5], fn=0, ids=IDS[:2])
    s1 = make_df(tp=[10, 0], fp=0, fn=0, ids=IDS[:2])
    write_run(root, "x", 0, "test", s0)
    write_run(root, "x", 1, "test", s1)
    chips, n = analysis.arm_chips("x", [0, 1], "test")
    assert n == 2
    assert chips.loc["c00", "iou"] == pytest.approx(0.75)
    assert chips.loc["c01", "iou"] == pytest.approx(0.5)


def test_arm_chips_counts_only_runs_with_outputs(root):
    write_run(root, "x", 0, "test", make_df())
    chips, n = analysis.arm_chips("x", [0, 1, 2], "test")
    assert n == 1
    assert len(chips) == N


def test_arm_chips_without_outputs(root):
    chips, n = analysis.arm_chips("missing", [0, 1], "test")
    assert n == 0
    assert chips.empty
    assert list(chips.columns) == list(analysis.CHIP_METRICS)


def test_arm_chips_all_nan_chip_stays_nan(root):
    df = make_df(ids=IDS[:2], tp=[5, 0], fp=[5, 0], fn=0)
    write_run(root, "x", 0, "test", df)
    write_run(root, "x", 1, "test", df)
    chips, _ = analysis.arm_chips("x", [0, 1], "test")
    assert np.isnan(chips.loc["c01", "iou"])


def test_undefined_conventions(root):
    df = make_df(
        ids=IDS[:2], ref_len=[0, 100], ext_len=[0, 100], skel_pred=[0, 100], skel_gt=[0, 100]
    )
    write_run(root, "x", 0, "test", df)
    chips, _ = analysis.arm_chips("x", [0], "test")
    assert np.isnan(chips.loc["c00", "relaxed_f1"])
    assert np.isnan(chips.loc["c00", "cldice"])
    assert chips.loc["c01", "relaxed_f1"] == pytest.approx(0.5)


def test_run_chips_reads_tagged_files(root):
    write_run(root, "x", 0, "test", make_df(tp=10, fp=0), tag="m7")
    assert analysis.run_chips("x", 0, "test") is None
    tagged = analysis.run_chips("x", 0, "test", tag="m7")
    assert (tagged["iou"] == 1.0).all()


def test_run_summaries(root):
    write_run(root, "x", 0, "test", make_df())
    s = analysis.run_summaries("x", [0, 1], "test")
    assert len(s) == 1
    assert s["iou"].iloc[0] == pytest.approx(5 / 10)


# 2. compare


def test_compare_counts_and_mean_diff():
    ids = pd.Index(IDS)
    d = 0.01 * np.arange(1, N + 1)
    a = pd.Series(0.5 + d, index=ids)
    b = pd.Series(0.5, index=ids)
    a.iloc[11] = np.nan
    b.iloc[10] = np.nan
    blocks = pd.Series([f"{x[0]}/{x[1]}/{x[2]}" for x in CHIP_ROWS], index=ids)
    res = analysis.compare(a, b, blocks, seed=0, n_resamples=999)
    assert res["n_chips"] == N
    assert res["n_dropped"] == 2
    assert res["n_pairs"] == 10
    assert res["n_blocks"] == 4
    assert res["mean_diff"] == pytest.approx(d[:10].mean())
    assert res["ci_low"] <= res["mean_diff"] <= res["ci_high"]
    assert res["r_rb"] == pytest.approx(1.0)
    assert res["p"] < 0.01


def test_compare_union_of_indices_drops_missing_chip():
    a = pd.Series([0.6, 0.7, 0.8, 0.9], index=["a", "b", "c", "d"])
    b = pd.Series([0.5, 0.5, 0.5], index=["a", "b", "e"])
    res = analysis.compare(a, b, pd.Series(dtype=object), n_resamples=99)
    assert res["n_chips"] == 5
    assert res["n_pairs"] == 2
    assert res["n_dropped"] == 3
    # Without a known block each chip is its own block.
    assert res["n_blocks"] == 2


def test_compare_identical_arms_has_nan_p():
    s = pd.Series(0.5, index=IDS)
    res = analysis.compare(s, s, pd.Series(dtype=object), n_resamples=99)
    assert np.isnan(res["p"])
    assert res["mean_diff"] == 0.0


def test_block_mean_ci():
    ids = pd.Index(IDS)
    v = pd.Series(np.arange(N, dtype=float), index=ids)
    v.iloc[0] = np.nan
    blocks = pd.Series([f"{x[0]}/{x[1]}/{x[2]}" for x in CHIP_ROWS], index=ids)
    mean, low, high = analysis.block_mean_ci(v, blocks, n_resamples=999)
    assert mean == pytest.approx(np.arange(1, N).mean())
    assert low < mean < high
    empty = analysis.block_mean_ci(pd.Series([np.nan], index=["a"]), blocks)
    assert all(np.isnan(x) for x in empty)


# 3. comparisons


def specs(**kw):
    return (
        dict(
            tests=[
                {"a": "A", "b": "B", "metrics": ["iou", "correctness", "apls"], "hypothesis": "H1"},
            ],
            exploratory=[{"a": "A", "b": "B", "metrics": ["iou"]}],
            differences=[{"a": "A", "b": "B", "metrics": ["iou"]}],
        )
        | kw
    )


def test_comparisons_holm_family_and_kinds(two_arms):
    t = analysis.comparisons(matrix(**specs()))
    fam = (t.kind == "test") & (t.test == "superiority")
    assert fam.sum() == 3
    expected = multipletests(t.loc[fam, "p"].to_numpy(), method="holm")[1]
    np.testing.assert_allclose(t.loc[fam, "p_holm"].to_numpy(), expected)
    expl = t[t.kind == "exploratory"]
    assert len(expl) == 1
    assert expl.p_holm.isna().all()
    assert expl.p.notna().all()
    diff = t[t.kind == "difference"]
    assert len(diff) == 1
    assert diff.hypothesis.iloc[0] == ""
    assert set(t.kind) == {"test", "exploratory", "difference"}
    assert (t[t.kind == "test"].hypothesis == "H1").all()


def test_comparisons_holm_ignores_exploratory_and_noninferiority(two_arms):
    m = matrix(
        tests=[
            {
                "a": "A",
                "b": "B",
                "metrics": ["iou"],
                "noninferior": {"correctness": 0.02},
            },
            {"a": "A", "b": "B", "metrics": ["apls"]},
        ],
        exploratory=[{"a": "A", "b": "B", "metrics": ["iou", "correctness"]}],
    )
    t = analysis.comparisons(m)
    fam = (t.kind == "test") & (t.test == "superiority")
    ps = t.loc[fam, "p"].to_numpy()
    assert len(ps) == 2
    np.testing.assert_allclose(t.loc[fam, "p_holm"].to_numpy(), multipletests(ps, method="holm")[1])
    assert t.loc[(t.test == "noninferiority"), "p_holm"].isna().all()


def test_comparisons_skips_arm_without_runs(two_arms):
    m = matrix(tests=[{"a": "A", "b": "C", "metrics": ["iou"]}], exploratory=[])
    assert analysis.comparisons(m).empty


def test_comparisons_spec_seeds_uses_one_run(two_arms):
    m = matrix(tests=[{"a": "A", "b": "B", "metrics": ["iou"], "seeds": [0]}])
    t = analysis.comparisons(m)
    assert (t.runs_a == 1).all()
    assert (t.runs_b == 1).all()
    m = matrix(tests=[{"a": "A", "b": "B", "metrics": ["iou"]}])
    assert (analysis.comparisons(m).runs_a == 2).all()


def test_comparisons_spec_seeds_missing_run_skips(two_arms):
    m = matrix(tests=[{"a": "A", "b": "B", "metrics": ["iou"], "seeds": [5]}])
    assert analysis.comparisons(m).empty


def test_comparisons_tag(two_arms):
    write_run(two_arms, "exp_a", 0, "test", arm_a_df(shift=10), tag="m7")
    write_run(two_arms, "exp_a", 1, "test", arm_a_df(shift=10), tag="m7")
    m = matrix(tests=[{"a": "A", "b": "B", "metrics": ["iou"], "a_tag": "m7"}])
    t = analysis.comparisons(m)
    assert t.a.iloc[0] == "A (m7)"
    assert t.b.iloc[0] == "B"
    untagged = analysis.comparisons(matrix(tests=[{"a": "A", "b": "B", "metrics": ["iou"]}]))
    assert t.mean_diff.iloc[0] > untagged.mean_diff.iloc[0]


def test_comparisons_tag_without_tagged_files_skips(two_arms):
    m = matrix(tests=[{"a": "A", "b": "B", "metrics": ["iou"], "a_tag": "none"}])
    assert analysis.comparisons(m).empty


def test_comparisons_noninferiority(two_arms):
    m = matrix(
        tests=[
            {"a": "A", "b": "B", "metrics": ["iou"], "noninferior": {"correctness": 0.02}},
            {"a": "B", "b": "A", "metrics": ["iou"], "noninferior": {"correctness": 0.02}},
        ]
    )
    t = analysis.comparisons(m)
    ni = t[t.test == "noninferiority"]
    assert len(ni) == 2
    assert (ni.margin == 0.02).all()
    assert (ni.metric == "correctness").all()
    for row in ni.itertuples():
        assert bool(row.noninferior) == (row.ci_low > -0.02)
    assert [bool(x) for x in ni.noninferior] == [True, False]
    sup = t[t.test == "superiority"]
    assert sup.noninferior.isna().all()


def test_comparisons_favors_follow_sign_of_r(two_arms):
    m = matrix(
        tests=[],
        exploratory=[
            {"a": "A", "b": "B", "metrics": ["iou"]},
            {"a": "B", "b": "A", "metrics": ["iou"]},
        ],
    )
    t = analysis.comparisons(m)
    ab, ba = t.iloc[0], t.iloc[1]
    assert ab.p < 0.05 and ab.r_rb > 0
    assert ab.favors_a and not ab.favors_b
    assert ba.r_rb < 0
    assert ba.favors_b and not ba.favors_a


def test_comparisons_favors_uses_holm_for_tests(two_arms):
    # A tiny alpha makes Holm-adjusted p non-significant while the raw p of the exploratory row
    # (same data) is judged separately.
    m = matrix(
        tests=[{"a": "A", "b": "B", "metrics": ["iou", "correctness"]}],
        exploratory=[{"a": "A", "b": "B", "metrics": ["iou"]}],
        alpha=0.0005,
    )
    t = analysis.comparisons(m)
    test_rows = t[t.kind == "test"]
    assert (test_rows.p_holm >= 0.0005).all()
    assert not test_rows.favors_a.any()
    assert t[t.kind == "exploratory"].favors_a.iloc[0] == (
        t[t.kind == "exploratory"].p.iloc[0] < 0.0005
    )


def test_comparisons_empty_without_specs(two_arms):
    assert analysis.comparisons(matrix(tests=[])).empty


def test_comparisons_no_favor_when_p_nan(two_arms):
    m = matrix(tests=[{"a": "A", "b": "A", "metrics": ["iou"]}])
    t = analysis.comparisons(m)
    assert np.isnan(t.p.iloc[0])
    assert not t.favors_a.iloc[0]
    assert not t.favors_b.iloc[0]


# 4. decide


def row(
    hyp="H",
    a="A",
    b="B",
    metric="iou",
    test="superiority",
    kind="test",
    fa=True,
    fb=False,
    ni=np.nan,
):
    return dict(
        kind=kind,
        hypothesis=hyp,
        a=a,
        b=b,
        metric=metric,
        test=test,
        favors_a=fa,
        favors_b=fb,
        noninferior=ni,
    )


def frame(*rows):
    return pd.DataFrame(list(rows))


def test_decide_supported():
    d = analysis.decide(frame(row(metric="iou"), row(metric="apls"), row(b="C", metric="iou")))
    r = d.iloc[0]
    assert r.status == "supported"
    assert (r.comparisons, r.holding) == (2, 2)
    assert r.contradicted == ""


def test_decide_partially_supported():
    d = analysis.decide(frame(row(b="B"), row(b="C", fa=False)))
    r = d.iloc[0]
    assert r.status == "partially supported"
    assert (r.comparisons, r.holding) == (2, 1)


def test_decide_not_supported():
    d = analysis.decide(frame(row(b="B", fa=False), row(b="C", fa=False)))
    assert d.iloc[0].status == "not supported"
    assert d.iloc[0].holding == 0


def test_decide_one_failing_metric_fails_comparison():
    d = analysis.decide(frame(row(metric="iou"), row(metric="apls", fa=False)))
    assert d.iloc[0].status == "not supported"
    assert d.iloc[0].comparisons == 1


def test_decide_contradicted_lists_metric_favoring_b():
    d = analysis.decide(frame(row(metric="iou"), row(metric="apls", fa=False, fb=True), row(b="C")))
    r = d.iloc[0]
    assert r.status == "partially supported"
    assert r.contradicted == "A vs B: apls"


def test_decide_noninferiority_failure():
    ok = frame(row(), row(test="noninferiority", metric="correctness", fa=False, ni=1.0))
    assert analysis.decide(ok).iloc[0].status == "supported"
    bad = frame(row(), row(test="noninferiority", metric="correctness", fa=False, ni=0.0))
    assert analysis.decide(bad).iloc[0].status == "not supported"


def test_decide_exploratory_only():
    d = analysis.decide(frame(row(kind="exploratory")))
    r = d.iloc[0]
    assert r.status == "no confirmatory test"
    assert r.comparisons == 0


def test_decide_ignores_empty_hypothesis_and_empty_frame():
    d = analysis.decide(frame(row(hyp=""), row(hyp="H2")))
    assert list(d.hypothesis) == ["H2"]
    assert analysis.decide(pd.DataFrame()).empty


def test_decide_hypotheses_are_separate():
    d = analysis.decide(frame(row(hyp="H1"), row(hyp="H2", fa=False)))
    assert dict(zip(d.hypothesis, d.status, strict=True)) == {
        "H1": "supported",
        "H2": "not supported",
    }


# 5. selections


def sel_matrix(**kw):
    sel = {"s1": {"candidates": ["A", "B", "C"], "baseline": "B", "metric": "iou"}} | kw
    return matrix(select=sel)


def test_selections_chooses_highest_mean(root):
    for seed, shift in ((0, 0), (1, 4)):
        write_run(root, "exp_a", seed, "val", make_df(tp=8 + shift))
        write_run(root, "exp_b", seed, "val", make_df(tp=5))
    s = analysis.selections(sel_matrix()).set_index("candidate")
    expected_a = np.mean([8 / 13, 12 / 17])
    assert s.loc["A", "value"] == pytest.approx(expected_a)
    assert s.loc["A", "n_runs"] == 2
    assert s.loc["A", "chosen"]
    assert not s.loc["B", "chosen"]
    assert s.loc["A", "beats_baseline"]
    assert not s.loc["B", "beats_baseline"]
    assert s.loc["B", "baseline_value"] == pytest.approx(0.5)
    assert (s.target == "val").all()


def test_selections_candidate_without_runs(root):
    write_run(root, "exp_a", 0, "val", make_df(tp=8))
    write_run(root, "exp_b", 0, "val", make_df(tp=5))
    s = analysis.selections(sel_matrix()).set_index("candidate")
    assert s.loc["C", "n_runs"] == 0
    assert np.isnan(s.loc["C", "value"])
    assert not s.loc["C", "chosen"]
    assert not s.loc["C", "beats_baseline"]
    assert s.loc["A", "chosen"]


def test_selections_none_chosen_without_any_runs(root):
    s = analysis.selections(sel_matrix())
    assert not s.chosen.any()


def test_selections_lower_wins_if_baseline_higher(root):
    write_run(root, "exp_a", 0, "val", make_df(tp=2))
    write_run(root, "exp_b", 0, "val", make_df(tp=8))
    s = analysis.selections(sel_matrix()).set_index("candidate")
    assert s.loc["B", "chosen"]
    assert not s.loc["A", "beats_baseline"]


def test_selections_spec_seeds_and_target(root):
    write_run(root, "exp_a", 0, "val", make_df(tp=8))
    write_run(root, "exp_a", 1, "val", make_df(tp=0))
    write_run(root, "exp_b", 0, "val", make_df(tp=5))
    write_run(root, "exp_a", 0, "test", make_df(tp=9))
    write_run(root, "exp_b", 0, "test", make_df(tp=1))
    s = analysis.selections(
        sel_matrix(s1=dict(candidates=["A"], baseline="B", metric="iou", seeds=[0]))
    )
    assert s.n_runs.iloc[0] == 1
    assert s.value.iloc[0] == pytest.approx(8 / 13)
    s = analysis.selections(
        sel_matrix(s1=dict(candidates=["A"], baseline="B", metric="iou", target="test"))
    )
    assert s.target.iloc[0] == "test"
    assert s.value.iloc[0] == pytest.approx(9 / 14)


def test_selections_empty_without_select(root):
    assert analysis.selections(matrix()).empty


# 6. arm_summary


def test_arm_summary_pooled_and_chip_columns(two_arms):
    # Make the two_arms seeds of A differ.
    write_run(two_arms, "exp_a", 1, "test", arm_a_df(shift=3))
    m = matrix()
    s = analysis.arm_summary(m)
    a = s[(s.arm == "A") & (s.target == "test")].iloc[0]
    j = [
        json.loads((two_arms / "runs" / "exp_a" / f"seed{k}" / "eval_test_best.json").read_text())
        for k in (0, 1)
    ]
    assert a.n_runs == 2
    assert a.iou == pytest.approx(np.mean([x["iou"] for x in j]))
    assert a.iou_sd == pytest.approx(np.std([x["iou"] for x in j], ddof=1))
    assert a.quality == pytest.approx(np.mean([x["quality"] for x in j]))
    chips, _ = analysis.arm_chips("exp_a", [0, 1], "test")
    for k in ("iou", "correctness", "apls"):
        assert a[f"chip_{k}"] == pytest.approx(chips[k].mean())
        assert a[f"chip_{k}_low"] <= a[f"chip_{k}"] <= a[f"chip_{k}_high"]
        assert a[f"chip_{k}_n"] == chips[k].notna().sum()
    assert set(s.target) == {"val", "test"}
    assert set(s.arm) == {"A", "B"}


def test_arm_summary_chip_mean_is_mean_of_seed_averages(root):
    write_run(root, "exp_a", 0, "test", make_df(tp=5, fp=5))
    write_run(root, "exp_a", 1, "test", make_df(tp=10, fp=0))
    s = analysis.arm_summary(matrix(arms={"A": "exp_a"}, targets=["test"]))
    assert s.chip_iou.iloc[0] == pytest.approx(0.75)


def test_arm_summary_single_run_sd_nan_and_missing_apls(root):
    write_run(root, "exp_a", 0, "test", make_df())
    s = analysis.arm_summary(matrix(arms={"A": "exp_a"}, targets=["test"]))
    r = s.iloc[0]
    assert r.n_runs == 1
    assert np.isnan(r.iou_sd)
    assert np.isnan(r.apls_tile_mean)
    assert "chip_apls" not in s


def test_arm_summary_skips_arm_without_runs(two_arms):
    s = analysis.arm_summary(matrix())
    assert "C" not in set(s.arm)


# 7. aoi_summary


def test_aoi_summary(root):
    i = np.arange(N)
    write_run(root, "exp_a", 0, "test", make_df(tp=5 + i, fp=5))
    write_run(root, "exp_b", 0, "test", make_df())
    a = analysis.aoi_summary(matrix(arms={"A": "exp_a", "B": "exp_b"}, targets=["test"]))
    r = a[(a.arm == "A") & (a.aoi == "vegas")].iloc[0]
    iou = (5 + i) / (10 + i)
    assert r.n_chips == 6
    assert r.iou == pytest.approx(iou[:6].mean())
    r = a[(a.arm == "A") & (a.aoi == "paris")].iloc[0]
    assert r.iou == pytest.approx(iou[6:].mean())
    assert set(a.arm) == {"A", "B"}
    assert (a[a.arm == "B"].iou == 0.5).all()


def test_aoi_summary_unknown_chips(root):
    write_run(root, "exp_a", 0, "test", make_df(ids=["zz1", "zz2"]))
    a = analysis.aoi_summary(matrix(arms={"A": "exp_a"}))
    assert list(a.aoi) == ["unknown"]
    assert a.n_chips.iloc[0] == 2


def test_aoi_summary_empty(root):
    assert analysis.aoi_summary(matrix(arms={"A": "exp_a"})).empty


# 8. run


DOC = """# Report

<!-- table: t: chip metrics -->
old
<!-- /table -->

<!-- table: t: tests -->
old
<!-- /table -->

<!-- table: t: hypotheses -->
old
<!-- /table -->

<!-- table: other: tests -->
keep
<!-- /table -->
"""


def test_run_fills_doc_and_writes_csvs(two_arms):
    doc = two_arms / "report.md"
    doc.write_text(DOC, encoding="utf-8")
    m = matrix(**specs())
    arms, comp = analysis.run(m, doc=doc)
    text = doc.read_text(encoding="utf-8")
    bodies = {mt.group(2): mt.group(3) for mt in MARKER.finditer(text)}
    assert bodies["t: chip metrics"].startswith("| Arm | Runs | IoU |")
    assert "| A | 2 |" in bodies["t: chip metrics"]
    assert "Holm" in bodies["t: tests"]
    assert "favors A" in bodies["t: tests"]
    assert "H1" in bodies["t: hypotheses"]
    assert "| H1 | 1 | 0 | not supported |" in bodies["t: hypotheses"]
    assert bodies["other: tests"] == "keep\n"
    assert "\nold\n" not in text
    out = two_arms / "t"
    for name in ("arms", "selections", "comparisons", "hypotheses", "aoi"):
        assert (out / f"{name}.csv").is_file()
    assert not arms.empty
    assert len(comp) == 5
    back = pd.read_csv(out / "comparisons.csv")
    assert len(back) == len(comp)


def test_run_without_doc_file_only_writes_csvs(two_arms):
    _arms, comp = analysis.run(matrix(**specs()), doc=two_arms / "nodoc.md")
    assert not (two_arms / "nodoc.md").exists()
    assert (two_arms / "t" / "arms.csv").is_file()
    assert not comp.empty


def test_run_with_no_outputs(root):
    doc = root / "report.md"
    doc.write_text(DOC, encoding="utf-8")
    arms, comp = analysis.run(matrix(**specs()), doc=doc)
    assert arms.empty
    assert comp.empty
    assert doc.read_text(encoding="utf-8") == DOC


def test_run_selection_table(two_arms):
    doc = two_arms / "report.md"
    doc.write_text("<!-- table: t: selection -->\n<!-- /table -->\n", encoding="utf-8")
    m = matrix(select={"s": {"candidates": ["A", "B"], "baseline": "B", "metric": "iou"}})
    analysis.run(m, doc=doc)
    body = doc.read_text(encoding="utf-8")
    assert "| s | A | 2 |" in body
    assert "yes" in body


# 9. report.collect


def test_collect_copies_m7_and_pseudo(tmp_path, monkeypatch):
    res, src_root, data = tmp_path / "results", tmp_path / "src_runs", tmp_path / "data"
    saved = {
        "na": {"name": "na", "data": {"label_train": "osm_now_fixed"}},
        "np": {
            "name": "np",
            "pseudo": {"teacher": "tt"},
            "data": {"label_train": "pseudo_tt_seed0"},
        },
    }
    monkeypatch.setattr(report, "results_dir", lambda: res)
    monkeypatch.setattr(report, "runs_dir", lambda: src_root)
    monkeypatch.setattr(report, "run_name", {"exp_a": "na", "exp_p": "np"}.get)
    monkeypatch.setattr(report, "runs", lambda m: [("exp_a", 0), ("exp_a", 1), ("exp_p", 0)])
    monkeypatch.setattr("orx.config.data_root", lambda cfg: data)

    for name, seed in (("na", 0), ("np", 0)):
        d = src_root / name / f"seed{seed}"
        d.mkdir(parents=True)
        (d / "done.json").write_text("{}")
        OmegaConf.save(OmegaConf.create(saved[name]), d / "config.yaml")
        (d / "eval_test_best.json").write_text('{"iou": 0.5}')
        (d / "eval_test_best_tiles.csv").write_text("id\nc0\n")
        (d / "other.txt").write_text("x")
    # Seed 1 of exp_a has no done.json.
    (src_root / "na" / "seed1").mkdir(parents=True)
    (src_root / "na" / "seed1" / "eval_test_best.json").write_text("{}")
    (src_root / "na" / "m7_grid.csv").write_text("a,b\n1,2\n")
    (src_root / "na" / "m7_best.json").write_text("{}")
    (src_root / "np" / "other_file.csv").write_text("x")
    label = data / "labels" / "pseudo_tt_seed0"
    label.mkdir(parents=True)
    (label / "pseudo.json").write_text('{"tau_high": 0.9}')

    n = report.collect(OmegaConf.create({"seeds": [0, 1], "experiments": ["exp_a", "exp_p"]}))

    assert n == 2
    na = res / "runs" / "na"
    assert (na / "seed0" / "eval_test_best.json").is_file()
    assert (na / "seed0" / "eval_test_best_tiles.csv").is_file()
    assert (na / "seed0" / "done.json").is_file()
    assert not (na / "seed0" / "other.txt").exists()
    assert not (na / "seed1").exists()
    assert (na / "m7_grid.csv").read_text() == "a,b\n1,2\n"
    assert (na / "m7_best.json").is_file()
    assert not (na / "seed0" / "pseudo.json").exists()
    npd = res / "runs" / "np"
    assert json.loads((npd / "seed0" / "pseudo.json").read_text()) == {"tau_high": 0.9}
    assert not (npd / "other_file.csv").exists()
    assert not list(npd.glob("m7_*"))


def test_blocks_of_empty_blocks_without_warning():
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = analysis._blocks_of(pd.Index(["a", "b"]), pd.Series(dtype=object))
    assert list(out) == ["a", "b"]


# 10. figures


def test_figures_writes_bars_grid_and_failures(two_arms, tmp_path, monkeypatch):
    import rasterio

    runs, data = tmp_path / "runs_dir", tmp_path / "data_root"
    (data / "images").mkdir(parents=True)
    (data / "labels" / "human_fixed").mkdir(parents=True)
    rng = np.random.default_rng(0)
    profile = {"driver": "GTiff", "width": 16, "height": 16, "dtype": "uint8"}
    for i in IDS:
        with rasterio.open(data / "images" / f"{i}.tif", "w", count=3, **profile) as dst:
            dst.write(rng.integers(0, 255, (3, 16, 16), dtype=np.uint8))
        label = np.zeros((1, 16, 16), np.uint8)
        label[0, 8] = 1
        with rasterio.open(
            data / "labels" / "human_fixed" / f"{i}.tif", "w", count=1, **profile
        ) as dst:
            dst.write(label)
    for exp in ("exp_a", "exp_b"):
        d = runs / exp / "seed0"
        d.mkdir(parents=True)
        maps = {i: rng.integers(0, 255, (16, 16), dtype=np.uint8) for i in IDS}
        np.savez_compressed(d / "probs_test_best.npz", **maps)
    monkeypatch.setattr("orx.paths.runs_dir", lambda: runs)
    monkeypatch.setattr("orx.config.data_root", lambda cfg: data)
    monkeypatch.setattr("orx.config.load_config", lambda exp: OmegaConf.create({"name": exp}))
    m = matrix(
        arms={"A": "exp_a", "B": "exp_b"},
        figures={
            "bars": {"reference": "B"},
            "grid": {"a": "B", "b": "A", "metric": "apls", "n": 4},
            "failures": {"arm": "A", "metric": "iou", "n": 3},
        },
    )
    made = analysis.figures(m, analysis.analyze(m))
    assert sorted(p.name for p in made) == [
        "failure_cases.jpg",
        "metric_bars.png",
        "qualitative_grid.jpg",
    ]
    assert all(p.stat().st_size > 0 for p in made)
    assert (tmp_path / "t" / "figures" / "metric_bars.pdf").is_file()


def test_figures_skip_grid_without_probabilities(two_arms, tmp_path, monkeypatch):
    monkeypatch.setattr("orx.paths.runs_dir", lambda: tmp_path / "no_runs")
    m = matrix(
        arms={"A": "exp_a", "B": "exp_b"},
        figures={"grid": {"a": "B", "b": "A", "metric": "apls", "n": 4}},
    )
    assert analysis.figures(m, analysis.analyze(m)) == []


def test_analyze_writes_where_report_reads(tmp_path, monkeypatch):
    # Redirecting orx.report.results_dir alone must redirect the outputs too. A synthetic check
    # that patched only this name once wrote its tables into the real results/ tree.
    monkeypatch.setattr(analysis, "run_name", lambda exp: exp)
    monkeypatch.setattr(report, "results_dir", lambda: tmp_path)
    write_chips(tmp_path)
    write_run(tmp_path, "exp_a", 0, "test", arm_a_df())
    analysis.analyze(matrix(arms={"A": "exp_a"}, targets=["test"]))
    assert (tmp_path / "t" / "arms.csv").is_file()


def test_spurious_counts_marking_layers_without_labels(root):
    cols = {f"{k}_{c}": 0 for k in analysis.MARKINGS for c in ("tp", "fp", "fn")}
    df = pd.DataFrame([cols] * 3)
    df.insert(0, "id", ["t0", "t1", "t2"])
    df.loc[0, "line_fp"] = 5  # predicted line without a labeled line counts
    df.loc[1, ["stop_fp", "stop_fn"]] = 5  # a labeled stop line does not count
    df.loc[2, ["arrow_fp", "crossing_fp"]] = 1  # two layers in one tile
    for seed in (0, 1):
        d = root / "runs" / "exp_a" / f"seed{seed}"
        d.mkdir(parents=True)
        df.to_csv(d / "eval_test_best_tiles.csv", index=False)
    s = analysis.spurious(matrix(kind="track_b", arms={"A": "exp_a", "B": "exp_b"}))
    assert s.arm.tolist() == ["A"]  # B has no runs
    row = s.iloc[0]
    assert (row.n_runs, row.tiles) == (2, 3)
    assert [row[k] for k in (*analysis.MARKINGS, "any")] == [1, 1, 0, 1, 2]


# 11. profile t1


def test_t1_profile_copies_track_b_with_tile_groups():
    t1, tb = analysis.PROFILES["t1"], analysis.PROFILES["track_b"]
    assert t1.blocks().empty
    ids = pd.Index(["a", "b", "c"])
    assert list(analysis._blocks_of(ids, t1.blocks())) == ["a", "b", "c"]
    for field in ("scorer", "chip", "pooled", "table", "aoi", "phase"):
        assert getattr(t1, field) == getattr(tb, field)
    assert analysis.LAYER_KINDS == ("track_b", "t1")


def layer_df(shift=0):
    """Tile counts of the five layers with distinct per-tile values."""
    from orx.layer_metrics import INSTANCE_LAYERS, LAYERS, LINE_TOLS

    i = np.arange(N)
    cols = {"id": list(IDS)}
    for name in LAYERS:
        cols |= {f"{name}_tp": 5 + i + shift, f"{name}_fp": 5 + (i % 3), f"{name}_fn": 5}
    for tol in LINE_TOLS:
        cols |= {
            f"line{tol}_ref_len": 100,
            f"line{tol}_ext_len": 100,
            f"line{tol}_ref_matched": 50 + i + shift,
            f"line{tol}_ext_matched": 50 + i + shift,
        }
    for k in INSTANCE_LAYERS:
        cols |= {f"{LAYERS[k]}_inst_{c}": 3 + (i % 2) + shift for c in ("tp", "fp", "fn")}
    return pd.DataFrame(cols)


def test_comparisons_t1_resamples_single_tiles(root):
    for seed in (0, 1):
        for name, shift in (("exp_a", 3), ("exp_b", 0)):
            d = root / "runs" / name / f"seed{seed}"
            d.mkdir(parents=True)
            layer_df(shift).to_csv(d / "eval_test_best_tiles.csv", index=False)
    m = matrix(
        kind="t1",
        tests=[{"a": "A", "b": "B", "metrics": ["miou"], "hypothesis": "H1"}],
    )
    t = analysis.comparisons(m)
    assert len(t) == 1
    row = t.iloc[0]
    assert row.n_chips == N
    assert row.n_blocks == row.n_chips
    assert row.mean_diff > 0


# seed-level re-analysis


def three_runs(root, a_apls, b_apls):
    for seed in (0, 1, 2):
        write_run(root, "exp_a", seed, "test", make_df(apls=a_apls(seed)))
        write_run(root, "exp_b", seed, "test", make_df(apls=b_apls(seed)))


def test_seed_comparisons_welch_over_run_means(root):
    three_runs(root, lambda s: 0.6 + 0.01 * s, lambda s: 0.5 + 0.02 * s)
    m = matrix(tests=[{"a": "A", "b": "B", "metrics": ["apls"]}])
    m.seeds = [0, 1, 2]
    row = analysis.seed_comparisons(m).iloc[0]
    ref = sps.ttest_ind([0.6, 0.61, 0.62], [0.5, 0.52, 0.54], equal_var=False)
    assert (row.n_runs_a, row.n_runs_b, row.n_chips) == (3, 3, N)
    assert not row.paired
    assert row.t == pytest.approx(ref.statistic)
    assert row.p == pytest.approx(ref.pvalue)
    assert row.p_holm == pytest.approx(ref.pvalue)
    assert bool(row.favors_a) and not bool(row.favors_b)


def test_seed_comparisons_keep_the_chips_of_the_chip_level_test(root):
    # c00 is undefined in every run of B, so it leaves the run means of A too.
    for seed in (0, 1, 2):
        a = make_df(apls=np.r_[10.0, np.full(N - 1, 0.6 + 0.01 * seed)])
        b = make_df(apls=np.r_[np.nan, np.full(N - 1, 0.5 + 0.02 * seed)])
        write_run(root, "exp_a", seed, "test", a)
        write_run(root, "exp_b", seed, "test", b)
    m = matrix(tests=[{"a": "A", "b": "B", "metrics": ["apls"]}])
    m.seeds = [0, 1, 2]
    row = analysis.seed_comparisons(m).iloc[0]
    assert row.n_chips == N - 1
    assert row.mean_diff == pytest.approx(0.61 - 0.52)


def test_seed_comparisons_pair_two_tags_of_the_same_runs(root):
    for seed in (0, 1, 2):
        write_run(root, "exp_a", seed, "test", make_df(apls=0.5 + 0.01 * seed))
        m7 = make_df(apls=0.52 + 0.01 * seed + 0.001 * seed**2)
        write_run(root, "exp_a", seed, "test", m7, tag="m7")
    m = matrix(exploratory=[{"a": "A", "a_tag": "m7", "b": "A", "metrics": ["apls"]}])
    m.seeds = [0, 1, 2]
    row = analysis.seed_comparisons(m).iloc[0]
    ref = sps.ttest_rel([0.52, 0.531, 0.544], [0.5, 0.51, 0.52])
    assert row.paired and row.kind == "exploratory" and row.a == "A (m7)"
    assert row.df == 2
    assert row.t == pytest.approx(ref.statistic)
    assert np.isnan(row.p_holm)


def test_seed_tables_sit_next_to_the_chip_results(root):
    three_runs(root, lambda s: 0.6 + 0.01 * s, lambda s: 0.5 + 0.02 * s)
    m = matrix(tests=[{"hypothesis": "H", "a": "A", "b": "B", "metrics": ["apls"]}])
    m.seeds = [0, 1, 2]
    out = analysis.analyze(m)
    bodies = analysis.tables(m, out)
    body = bodies["t: seed-level tests"]
    assert "Chip-level result" in body and "| 3 vs 3 |" in body and "favors A" in body
    hyp = bodies["t: seed-level hypotheses"]
    assert "| H | 1 | 1 | supported | supported |" in hyp
    assert (root / "t" / "seed_comparisons.csv").is_file()
