"""Unit tests of the 2 x 2 analysis in orx.factorial."""

import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

from orx import factorial as fa
from orx.ablate import load_matrix
from orx.config import load_config
from orx.data.label_errors import SETS
from orx.stats import holm, run_test


@pytest.fixture(scope="module")
def m():
    return load_matrix("e_a10")


def test_weights_of_the_matrix(m):
    w = fa.weights(m.report.arms)
    np.testing.assert_allclose(w["offset"] + w["roads"], w["total"])
    assert w["offset"].sum() == 0 and w["roads"].sum() == 0
    cells = [(int(a.offset), int(a.roads)) for a in m.report.arms.values()]
    sign = {(0, 0): 1, (1, 0): -1, (0, 1): -1, (1, 1): 1}
    assert w["interaction"].tolist() == [sign[c] for c in cells]
    assert w["difference"].tolist() == [o - r for o, r in cells]


def test_weights_need_all_four_combinations():
    arms = {"a": (0, 0), "b": (1, 0), "c": (0, 1), "d": (0, 1)}
    cfg = OmegaConf.create({k: {"offset": o, "roads": r} for k, (o, r) in arms.items()})
    with pytest.raises(ValueError):
        fa.weights(cfg)
    del cfg["d"]
    with pytest.raises(ValueError):
        fa.weights(cfg)


@pytest.fixture(scope="module")
def values(m):
    rng = np.random.default_rng(0)
    rows = []
    for setting in m.report.width:
        for outcome in fa.outcomes(m):
            for arm, a in m.report.arms.items():
                # Deviations with mean 0. Their spread differs by arm and outcome.
                d = rng.uniform(0.01, 0.05)
                for seed, noise in enumerate((-d, 0.0, d)):
                    y = 1.0 + 2.0 * a.offset + 0.5 * a.roads + noise
                    rows.append((setting, outcome, arm, seed, y))
    return pd.DataFrame(rows, columns=["threshold", "outcome", "arm", "seed", "value"])


def test_effects_recover_the_design(m, values):
    df = fa.effects(values, m)
    by = df.set_index(["threshold", "outcome", "effect"]).sort_index()
    for key in by.index.droplevel("effect").unique():
        x = by.loc[key]
        assert x.loc["offset", "estimate"] == pytest.approx(2.0)
        assert x.loc["roads", "estimate"] == pytest.approx(0.5)
        assert x.loc["total", "estimate"] == pytest.approx(2.5)
        assert x.loc["difference", "estimate"] == pytest.approx(1.5)
        assert x.loc["interaction", "estimate"] == pytest.approx(0.0, abs=1e-9)
        assert x.loc[["offset", "roads"], "share"].sum() == pytest.approx(1.0)
        assert x.loc["offset", "runs"] == 12
    tested = df["effect"].isin(["offset", "roads", "difference"])
    tested &= df["outcome"].isin(["width", "iou", "apls"])
    assert df.loc[tested, "p_holm"].notna().all()
    assert df.loc[~tested, "p_holm"].isna().all()
    assert (df.loc[~tested, "family"] == "").all()
    for setting in m.report.width:
        for family, names in m.report.tests.items():
            sel = tested & (df["threshold"] == setting) & df["outcome"].isin(list(names))
            assert sel.sum() == 3 * len(names)
            assert (df.loc[sel, "family"] == family).all()
            expected = holm(df.loc[sel, "p"].to_numpy(), m.report.alpha)
            np.testing.assert_allclose(df.loc[sel, "p_holm"], expected)


def test_difference_is_welch_between_the_arms_with_one_error(m, values):
    x = fa.effects(values, m).set_index(["threshold", "outcome", "effect"]).sort_index()
    v = values[(values["threshold"] == "default") & (values["outcome"] == "width")]
    one = {(int(a.offset), int(a.roads)): arm for arm, a in m.report.arms.items()}
    a, b = (v.loc[v["arm"] == one[c], "value"].to_numpy() for c in ((1, 0), (0, 1)))
    ref, row = run_test(a, b), x.loc[("default", "width", "difference")]
    assert row["estimate"] == pytest.approx(ref["mean_diff"])
    for key in ("t", "df", "p", "ci_low", "ci_high"):
        assert row[key] == pytest.approx(ref[key]), key


def cells(table, rows):
    lines = table.split("\n")
    assert len(lines) == rows + 2
    assert set(lines[1]) == {"|", "-"}
    assert len({x.count("|") for x in lines}) == 1
    return [[c.strip() for c in x.split("|")[1:-1]] for x in lines[2:]]


def test_arm_and_effect_tables(m, values):
    assert [r[0] for r in cells(fa.arm_table(values, m, "default"), 4)] == list(m.report.arms)
    rows = cells(fa.effect_table(fa.effects(values, m), "tuned"), 20)
    untested = {fa.OUTCOMES[o][0] for o in m.report.descriptive}
    for r in rows:
        empty = r[0] in untested or r[1] == "Interaction"
        assert (r[3:6] == ["", "", ""]) if empty else all(r[3:6])


def test_label_table():
    cols = ["human_shared_m", "human_only_m", "osm_shared_m", "osm_only_m"]
    labels = pd.DataFrame([[900, 100, 800, 200]] * 3, columns=cols)
    labels["aoi"] = ["a", "a", "b"]
    rows = cells(fa.label_table(labels), 3)
    assert rows[-1][:2] == ["All", "3"]


def test_matrix_is_consistent(m):
    exps = [a.exp for a in m.report.arms.values()]
    for exp in exps:
        load_config(exp)
    for matrix in m.report.width.values():
        groups = load_matrix(matrix).report.groups
        assert set(m.report.arms) <= set(groups)
        for arm, a in m.report.arms.items():
            assert list(groups[arm]) == [a.exp]
    assert {load_config(e).data.label_train for e in m.experiments} == set(SETS)
