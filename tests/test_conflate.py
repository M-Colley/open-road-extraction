import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf
from shapely.geometry import LineString, MultiLineString

from orx.conflate import (
    OUTCOMES,
    by_class,
    chip_missing,
    components,
    delete_ways,
    per_aoi,
    recovery,
    roads,
    split_outcomes,
    tables,
)


def _ways(n_res=10, n_srv=3, n_pri=1, n_out=4):
    classes = ["residential"] * n_res + ["service"] * n_srv + ["primary"] * n_pri
    classes += ["residential"] * n_out
    df = pd.DataFrame({"osmid": np.arange(len(classes)) + 100, "highway": classes})
    inside = np.array([True] * (n_res + n_srv + n_pri) + [False] * n_out)
    return df, inside


def test_delete_ways_counts_per_class_and_outside_untouched():
    df, inside = _ways()
    mask = delete_ways(df, inside, 0.2, [0, 1], "aoi")
    assert set(mask) == {0, 1}
    for m in mask.values():
        for hw, k in {"residential": 2, "service": 1, "primary": 0}.items():
            sel = (df["highway"] == hw).to_numpy() & inside
            assert m[sel].sum() == k
        assert not m[~inside].any()


def test_delete_ways_seed_determinism_and_variation():
    df, inside = _ways(n_res=50, n_srv=0, n_pri=0, n_out=0)
    a = delete_ways(df, inside, 0.2, [0, 1], "aoi")
    b = delete_ways(df, inside, 0.2, [0, 1], "aoi")
    np.testing.assert_array_equal(a[0], b[0])
    assert a[0].sum() == 10
    assert not np.array_equal(a[0], a[1])


def test_delete_ways_row_order_invariant():
    df, inside = _ways(n_res=50, n_srv=7, n_pri=0, n_out=5)
    mask = delete_ways(df, inside, 0.2, [0], "aoi")[0]
    perm = np.random.default_rng(0).permutation(len(df))
    shuffled = df.iloc[perm].reset_index(drop=True)
    mask2 = delete_ways(shuffled, inside[perm], 0.2, [0], "aoi")[0]
    assert set(df["osmid"][mask]) == set(shuffled["osmid"][mask2])


def test_components_shared_endpoint_one_piece():
    parts = np.array([LineString([(0, 0), (10, 0)]), LineString([(10, 0), (10, 10)])], dtype=object)
    comp = components(parts)
    assert comp[0] == comp[1]


def test_components_far_lines_two_pieces():
    parts = np.array([LineString([(0, 0), (10, 0)]), LineString([(0, 10), (10, 10)])], dtype=object)
    comp = components(parts)
    assert comp[0] != comp[1]
    assert len(set(comp)) == 2


def test_components_empty():
    assert len(components(np.array([], dtype=object))) == 0


WAYS = [
    LineString([(0, 0), (200, 0)]),
    LineString([(0, 100), (200, 100)]),
    LineString([(50, 0), (50, 100)]),
]
EDGES = [
    LineString([(0, 1), (200, 1)]),
    LineString([(0, 100), (200, 100)]),
    LineString([(50, 1), (50, 100)]),
    LineString([(100, 50), (200, 50)]),
    LineString([(150, 20), (155, 20)]),
]


def _task(ways=WAYS, highway=("residential", "residential", "service"), gt=None, edges=EDGES, **kw):
    gt = MultiLineString(WAYS) if gt is None else gt
    task = {
        "id": "chip0",
        "edges": [e.wkb for e in edges],
        "gt": gt.wkb,
        "ways": np.array([w.wkb for w in ways], dtype=object),
        "highway": np.array(highway, dtype=object),
        "deleted": {
            0: np.array([False, True, False]),
            1: np.array([False, False, False]),
        },
        "valid_km2": 0.04,
        "buffer_m": 5,
        "tolerance_m": 5,
        "min_length_m": 10,
        "far_ways": np.array([w.wkb for w in ways], dtype=object),
        "far_m": 5,
    }
    return task | kw


def test_chip_missing_hand_case():
    out = chip_missing(_task())
    rows = {r["deletion_seed"]: r for r in out["rows"]}
    s0, s1 = rows[0], rows[1]
    assert s0["id"] == "chip0"
    assert s0["valid_km2"] == 0.04
    expected = {
        "graph_m": 604,
        "gt_m": 500,
        "cand_m": 290,
        "cand_match_m": 190,
        "n_pieces": 3,
        "deleted_m": 190,
        "deleted_match_m": 190,
        "absent_m": 0,
        "absent_match_m": 0,
    }
    for k, v in expected.items():
        assert s0[k] == pytest.approx(v, abs=1e-3), k
    assert s1["cand_m"] == pytest.approx(100, abs=1e-3)
    assert s1["cand_match_m"] == pytest.approx(0, abs=1e-3)
    assert s1["n_pieces"] == 1
    assert s1["deleted_m"] == pytest.approx(0, abs=1e-3)
    cls = [c for c in out["classes"] if c["deletion_seed"] == 0]
    assert len(cls) == 1
    assert cls[0]["highway"] == "residential"
    assert cls[0]["deleted_m"] == pytest.approx(190, abs=1e-3)
    assert cls[0]["deleted_match_m"] == pytest.approx(190, abs=1e-3)
    assert not [c for c in out["classes"] if c["deletion_seed"] == 1]
    assert {c["deletion_seed"] for c in out["candidates"]} == {0, 1}
    assert len([c for c in out["candidates"] if c["deletion_seed"] == 0]) >= 3


def test_chip_missing_absent_road():
    # The centerline lies 50 m from every way and the graph covers it.
    far = LineString([(0, 50), (100, 50)])
    task = _task(
        ways=[WAYS[0]],
        highway=("residential",),
        gt=far,
        edges=[far],
        deleted={0: np.array([False])},
    )
    row = chip_missing(task)["rows"][0]
    assert row["gt_m"] == pytest.approx(100)
    assert row["absent_m"] == pytest.approx(100, abs=1e-3)
    assert row["absent_match_m"] == pytest.approx(100, abs=1e-3)
    assert row["deleted_m"] == pytest.approx(0, abs=1e-3)
    assert row["n_pieces"] == 1


def test_chip_missing_far_equals_absent_when_far_m_is_buffer_m():
    for task in (
        _task(),
        _task(ways=[WAYS[0]], highway=("residential",), gt=LineString([(0, 50), (100, 50)])),
    ):
        task["deleted"] = {0: np.zeros(len(task["highway"]), dtype=bool)}
        row = chip_missing(task)["rows"][0]
        assert row["absent_far_m"] == pytest.approx(row["absent_m"], abs=1e-3)
        assert row["absent_far_match_m"] == pytest.approx(row["absent_match_m"], abs=1e-3)


@pytest.mark.parametrize(
    ("edge_y", "match_m", "far_match_m"),
    [(30, 100, 100), (7, 100, 0), (60, 0, 0)],
)
def test_chip_missing_absent_split_at_far_m(edge_y, match_m, far_match_m):
    # One way at y=0. Centerline A at y=7 is absent and within 10 m of the way.
    # Centerline B at y=30 is absent and beyond 10 m.
    way = LineString([(0, 0), (100, 0)])
    a = LineString([(0, 7), (100, 7)])
    b = LineString([(0, 30), (100, 30)])
    task = _task(
        ways=[way],
        highway=("residential",),
        gt=MultiLineString([a, b]),
        edges=[LineString([(0, edge_y), (100, edge_y)])],
        deleted={0: np.array([False])},
        far_m=10,
    )
    row = chip_missing(task)["rows"][0]
    assert row["gt_m"] == pytest.approx(200, abs=1e-3)
    assert row["absent_m"] == pytest.approx(200, abs=1e-3)
    assert row["absent_far_m"] == pytest.approx(100, abs=1e-3)
    assert row["absent_match_m"] == pytest.approx(match_m, abs=1e-3)
    assert row["absent_far_match_m"] == pytest.approx(far_match_m, abs=1e-3)
    assert row["deleted_m"] == pytest.approx(0, abs=1e-3)
    # Without far ways nothing lies within far_m, so every absent road is far.
    row = chip_missing(task | {"far_ways": np.array([], dtype=object)})["rows"][0]
    assert row["absent_far_m"] == pytest.approx(200, abs=1e-3)


def test_chip_missing_without_edges():
    out = chip_missing(_task(edges=[]))
    assert len(out["rows"]) == 2
    for r in out["rows"]:
        assert r["cand_m"] == 0
        assert r["n_pieces"] == 0
        assert r["graph_m"] == 0
    assert out["candidates"] == []


def _rows():
    rng = np.random.default_rng(0)
    recs = []
    for arm in ("B0", "B0+M5"):
        for seed in (0, 1):
            for dseed in (0, 1):
                for b in range(6):
                    cand = rng.uniform(100, 300)
                    dele = rng.uniform(50, 150)
                    absent = rng.uniform(20, 80)
                    far = absent * rng.uniform(0.3, 0.7)
                    boost = 0.1 if arm == "B0+M5" else 0.0
                    recs.append(
                        {
                            "arm": arm,
                            "seed": seed,
                            "deletion_seed": dseed,
                            "block": f"aoi{b % 2}/b{b}",
                            "aoi": f"aoi{b % 2}",
                            "id": f"c{b}",
                            "valid_km2": 0.5,
                            "gt_m": cand + dele,
                            "cand_m": cand,
                            "cand_match_m": cand * (0.5 + boost) * rng.uniform(0.9, 1.0),
                            "n_pieces": int(rng.integers(1, 5)),
                            "deleted_m": dele,
                            "deleted_match_m": dele * (0.4 + boost) * rng.uniform(0.9, 1.0),
                            "absent_m": absent,
                            "absent_match_m": absent * (0.3 + boost) * rng.uniform(0.9, 1.0),
                            "absent_far_m": far,
                            "absent_far_match_m": far * (0.2 + boost) * rng.uniform(0.9, 1.0),
                        }
                    )
    return pd.DataFrame(recs)


def _cfg(far_m=10.0):
    missing = {"buffer_m": 5.0, "tolerance_m": 5.0, "min_length_m": 10.0}
    if far_m is not None:
        missing["far_m"] = far_m
    return OmegaConf.create(
        {
            "name": "e_a6",
            "missing": missing,
            "report": {
                "arms": {"B0": "p3_b0", "B0+M5": "p3_b0_m5"},
                "reference": "B0",
                "seed": 0,
                "n_resamples": 200,
            },
        }
    )


def test_recovery_pooled_diff_and_ci():
    rows, m = _rows(), _cfg()
    rec = recovery(rows, m)
    assert len(rec) == len(OUTCOMES) * 3
    for name, (num, den, scale, _) in OUTCOMES.items():
        sub = rec[rec["outcome"] == name].set_index("arm")
        assert set(sub.index) == {"B0", "B0+M5", "B0+M5 minus B0"}
        ratio = {}
        for arm in ("B0", "B0+M5"):
            g = rows[rows["arm"] == arm]
            ratio[arm] = g[num].sum() / g[den].sum() * scale
            assert sub.loc[arm, "pooled"] == pytest.approx(ratio[arm])
            assert sub.loc[arm, "ci_low"] <= ratio[arm] <= sub.loc[arm, "ci_high"]
        d = sub.loc["B0+M5 minus B0"]
        assert d["pooled"] == pytest.approx(ratio["B0+M5"] - ratio["B0"])
        assert d["ci_low"] <= d["pooled"] <= d["ci_high"]
        assert d["ci_low"] < d["ci_high"]


def _near(rows):
    return rows.assign(
        absent_near_m=rows["absent_m"] - rows["absent_far_m"],
        absent_near_match_m=rows["absent_match_m"] - rows["absent_far_match_m"],
    )


def test_split_outcomes_names_follow_thresholds():
    names = list(split_outcomes(_cfg(10.0)))
    assert names == [
        "Recall of absent roads 5 to 10 m from OSM",
        "Recall of absent roads beyond 10 m from OSM",
    ]
    assert list(split_outcomes(_cfg(7.5)))[1] == "Recall of absent roads beyond 7.5 m from OSM"
    # Without far_m the far threshold equals buffer_m.
    assert list(split_outcomes(_cfg(None))) == [
        "Recall of absent roads 5 to 5 m from OSM",
        "Recall of absent roads beyond 5 m from OSM",
    ]
    near, far = split_outcomes(_cfg()).values()
    assert near[:2] == ("absent_near_match_m", "absent_near_m")
    assert far[:2] == ("absent_far_match_m", "absent_far_m")


def test_recovery_split_outcomes():
    rows, m = _near(_rows()), _cfg()
    outcomes = split_outcomes(m)
    rec = recovery(rows, m, outcomes)
    assert len(rec) == len(outcomes) * 3
    assert set(rec["outcome"]) == set(outcomes)
    for name, (num, den, scale, _) in outcomes.items():
        sub = rec[rec["outcome"] == name].set_index("arm")
        assert set(sub.index) == {"B0", "B0+M5", "B0+M5 minus B0"}
        ratio = {}
        for arm in ("B0", "B0+M5"):
            g = rows[rows["arm"] == arm]
            ratio[arm] = g[num].sum() / g[den].sum() * scale
            assert sub.loc[arm, "pooled"] == pytest.approx(ratio[arm])
        diff = sub.loc["B0+M5 minus B0", "pooled"]
        assert diff == pytest.approx(ratio["B0+M5"] - ratio["B0"])


def _strata_classes(rows):
    strata = pd.DataFrame(
        {
            "aoi": ["aoi0", "aoi0", "aoi1"],
            "highway": ["residential", "service", "residential"],
            "ways": [10, 5, 8],
            "deleted": [2, 1, 2],
        }
    )
    recs = []
    for (arm, seed, dseed), g in rows.groupby(["arm", "seed", "deletion_seed"]):
        for hw, frac in (("residential", 0.7), ("service", 0.3)):
            recs.append(
                {
                    "id": "c0",
                    "deletion_seed": dseed,
                    "highway": hw,
                    "deleted_m": g["deleted_m"].sum() * frac,
                    "deleted_match_m": g["deleted_match_m"].sum() * frac,
                    "arm": arm,
                    "seed": seed,
                    "aoi": "aoi0",
                    "block": "aoi0/b0",
                }
            )
    return strata, pd.DataFrame(recs)


def test_tables_four_keys():
    rows, m = _rows(), _cfg()
    arms = list(m.report.arms)
    strata, classes = _strata_classes(rows)
    rec = recovery(rows, m)
    rd = roads(rows, strata)
    cls = by_class(classes, strata, arms)
    aoi = per_aoi(rows, arms)
    assert rd["aoi"].tolist() == ["aoi0", "aoi1", "total"]
    assert rd.loc[rd["aoi"] == "total", "ways"].iloc[0] == 23
    assert cls["highway"].tolist() == ["residential", "service"]
    out = tables(m, rec, rd, cls, aoi)
    assert set(out) == {
        "e_a6: missing roads",
        "e_a6: recovery",
        "e_a6: road classes",
        "e_a6: per AOI",
    }
    assert all(isinstance(v, str) and v for v in out.values())
    assert "Absent road km beyond 10 m" in out["e_a6: missing roads"]


def test_tables_split_adds_absent_by_distance():
    rows, m = _rows(), _cfg()
    arms = list(m.report.arms)
    strata, classes = _strata_classes(rows)
    rd = roads(rows, strata)
    by_aoi = rd[rd["aoi"] != "total"]
    total = rd.loc[rd["aoi"] == "total", "absent_far_km"].iloc[0]
    assert total == pytest.approx(by_aoi["absent_far_km"].sum())
    split = recovery(_near(rows), m, split_outcomes(m))
    out = tables(
        m, recovery(rows, m), rd, by_class(classes, strata, arms), per_aoi(rows, arms), split
    )
    assert "e_a6: absent roads by distance" in out
    assert len(out) == 5
    assert "Recall of absent roads beyond 10 m from OSM" in out["e_a6: absent roads by distance"]
    assert "Absent road km beyond 10 m" in out["e_a6: missing roads"]
