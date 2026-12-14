"""E-A6 (plan Section 6.3, preregistration Phase 4): missing-road recovery by conflation.

A deletion removes 20% of the current OSM ways of every AOI and road class that intersect the
test region. The M7 road graph of a run (`orx vectorize`) is conflated against the remaining
OSM: the candidates are the graph parts farther than `buffer_m` from every remaining way, minus
connected pieces shorter than `min_length_m`. The human centerlines give the missing roads, the
parts farther than `buffer_m` from every remaining way. Deleted roads lie within `buffer_m` of a
deleted way, and absent roads lie farther than `buffer_m` from every way. The absent roads
farther than `far_m` from every way form a subset (exploratory), which separates roads that OSM
lacks from OSM roads offset from their centerline. A line part within `tolerance_m` of a
geometry matches it. All lengths are in metres in the CRS of the AOI.

`orx ablate --matrix e_a6 --stage missing` writes per run `missing_<target>_<ckpt>_chips.csv`
(lengths per chip and deletion seed), `missing_<target>_<ckpt>_classes.csv` (deleted roads per
road class), and `candidates_<target>_<ckpt>_del<seed>.geojson` (EPSG:4326, for RapiD or JOSM).
`orx report --matrix e_a6` pools the lengths and fills the E-A6 tables of `docs/report.md`.
"""

from __future__ import annotations

import hashlib
import json
import logging
import zlib
from dataclasses import dataclass

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from omegaconf import DictConfig, OmegaConf

from orx.stats import block_ratio_ci

log = logging.getLogger(__name__)

# Candidate parts closer than this (metres) belong to one connected piece.
TOUCH_M = 0.01


def delete_ways(ways: pd.DataFrame, inside: np.ndarray, fraction: float, seeds, aoi: str) -> dict:
    """Deletion masks over `ways` per seed.

    Each stratum holds the ways of one road class (`highway`) with `inside` set. A deletion draws
    floor(fraction n + 0.5) of the n ways of a stratum uniformly without replacement. The draw of
    a stratum depends only on the seed, the AOI, the class, and the OSM ids of the stratum.
    """
    inside = np.asarray(inside, dtype=bool)
    highway = ways["highway"].astype(str).to_numpy()
    osmid = ways["osmid"].to_numpy()
    out = {int(s): np.zeros(len(ways), dtype=bool) for s in seeds}
    for hw in sorted(set(highway[inside])):
        idx = np.flatnonzero(inside & (highway == hw))
        idx = idx[np.argsort(osmid[idx], kind="stable")]
        k = int(np.floor(fraction * len(idx) + 0.5))
        for s in out:
            rng = np.random.default_rng([s, zlib.crc32(f"{aoi}/{hw}".encode())])
            out[s][rng.choice(idx, size=k, replace=False)] = True
    return out


def components(parts: np.ndarray) -> np.ndarray:
    """Index of the connected piece of every line in `parts` (lines closer than TOUCH_M touch)."""
    if len(parts) == 0:
        return np.zeros(0, dtype=int)
    blobs = shapely.get_parts(shapely.union_all(shapely.buffer(parts, TOUCH_M)))
    hit = shapely.STRtree(blobs).query(parts, predicate="intersects")
    comp = np.full(len(parts), -1)
    comp[hit[0]] = hit[1]
    return comp


def _union(geoms) -> shapely.Geometry:
    return shapely.union_all(np.asarray(geoms, dtype=object))


def _lines(geom: shapely.Geometry) -> np.ndarray:
    parts = shapely.get_parts(geom)
    return parts[(shapely.get_type_id(parts) == 1) & (shapely.length(parts) > 0)]


def chip_missing(task: dict) -> dict:
    """Worker: the E-A6 lengths and candidates of one chip for every deletion seed.

    `task` holds `id`, `edges` (WKB graph edges), `gt` (WKB human centerlines), `ways` (WKB OSM
    ways near the chip), `highway` (their classes), `deleted` (seed to a boolean mask over
    `ways`), `far_ways` (WKB OSM ways within `far_m` of the chip), `valid_km2`, `buffer_m`,
    `tolerance_m`, `min_length_m`, and `far_m`.
    """
    buf, tol, min_len = task["buffer_m"], task["tolerance_m"], task["min_length_m"]
    far_zone = shapely.buffer(_union(shapely.from_wkb(task["far_ways"])), task["far_m"])
    pred = _union(shapely.from_wkb(task["edges"])) if len(task["edges"]) else shapely.Point()
    gt = shapely.from_wkb(task["gt"])
    ways = np.asarray(shapely.from_wkb(task["ways"]), dtype=object)
    highway = np.asarray(task["highway"], dtype=object)
    gt_zone = shapely.buffer(gt, tol)
    rows, classes, cands = [], [], []
    for seed, deleted in task["deleted"].items():
        deleted = np.asarray(deleted, dtype=bool)
        keep_zone = shapely.buffer(_union(ways[~deleted]), buf)
        del_zone = shapely.buffer(_union(ways[deleted]), buf)
        parts = _lines(shapely.difference(pred, keep_zone))
        comp = components(parts)
        lengths = shapely.length(parts)
        comp_len = np.bincount(comp, weights=lengths) if len(parts) else np.zeros(0)
        kept = np.flatnonzero(comp_len >= min_len)
        cand = _union(parts[np.isin(comp, kept)])
        cand_zone = shapely.buffer(cand, tol)
        missing = shapely.difference(gt, keep_zone)
        m_del = shapely.intersection(missing, del_zone)
        m_abs = shapely.difference(missing, del_zone)
        m_far = shapely.difference(m_abs, far_zone)
        rows.append(
            {
                "id": task["id"],
                "deletion_seed": int(seed),
                "valid_km2": task["valid_km2"],
                "graph_m": pred.length,
                "gt_m": gt.length,
                "cand_m": cand.length,
                "cand_match_m": shapely.intersection(cand, gt_zone).length,
                "n_pieces": len(kept),
                "deleted_m": m_del.length,
                "deleted_match_m": shapely.intersection(m_del, cand_zone).length,
                "absent_m": m_abs.length,
                "absent_match_m": shapely.intersection(m_abs, cand_zone).length,
                "absent_far_m": m_far.length,
                "absent_far_match_m": shapely.intersection(m_far, cand_zone).length,
            }
        )
        for hw in sorted(set(highway[deleted])):
            zone = shapely.buffer(_union(ways[deleted & (highway == hw)]), buf)
            part = shapely.intersection(missing, zone)
            classes.append(
                {
                    "id": task["id"],
                    "deletion_seed": int(seed),
                    "highway": hw,
                    "deleted_m": part.length,
                    "deleted_match_m": shapely.intersection(part, cand_zone).length,
                }
            )
        for i, k in enumerate(kept):
            merged = shapely.line_merge(shapely.multilinestrings(parts[comp == k]))
            for line in _lines(merged):
                cands.append({"deletion_seed": int(seed), "piece": i, "wkb": line.wkb})
    return {"id": task["id"], "rows": rows, "classes": classes, "candidates": cands}


@dataclass
class Context:
    """The test chips and the OSM ways of E-A6 with their deletion masks, shared by all runs."""

    chips: pd.DataFrame  # id, aoi, crs, geometry (valid footprint in the AOI CRS), valid_km2
    ways: dict[str, gpd.GeoDataFrame]  # per AOI: osmid, highway, geometry in the AOI CRS
    deleted: dict[str, dict[int, np.ndarray]]  # per AOI and seed: a mask over the ways
    digest: str  # SHA-256 of the deleted OSM ids per AOI and seed


def context(m: DictConfig) -> Context:
    """Build the E-A6 context of a matrix and write its deletion tables to `results/<name>/`."""
    from orx.config import load_config, load_data_config
    from orx.data.dataset import split_dataset
    from orx.data.osm import load_roads
    from orx.evaluate import target_config
    from orx.paths import data_dir, results_dir

    mc = m.missing
    data_cfg, split = target_config(load_config(m.experiments[0]), mc.target)
    ids = split_dataset(data_cfg, split, train=False).rows["id"].astype(str)
    osm_cfg = load_data_config("spacenet")
    table = gpd.read_parquet(data_dir() / osm_cfg.root / "processed.parquet")
    table = table[table["id"].isin(set(ids))]
    if len(table) != len(ids):
        raise KeyError(f"{len(ids) - len(table)} test chips are missing in processed.parquet")
    chips, ways, deleted, strata, drawn = [], {}, {}, [], []
    for aoi, group in table.groupby("aoi", sort=True):
        crs = group["crs"].iloc[0]
        foot = group.to_crs(crs).geometry
        chips.append(
            pd.DataFrame(
                {
                    "id": group["id"].to_numpy(),
                    "aoi": aoi,
                    "crs": crs,
                    "geometry": foot.to_numpy(),
                    "valid_km2": foot.area.to_numpy() / 1e6,
                }
            )
        )
        roads = load_roads(aoi, mc.snapshot, osm_cfg).to_crs(crs)
        roads = roads[["osmid", "highway", "geometry"]].reset_index(drop=True)
        roads["highway"] = roads["highway"].astype(str)
        inside = roads.intersects(shapely.union_all(foot.to_numpy())).to_numpy()
        masks = delete_ways(roads, inside, float(mc.fraction), mc.deletion_seeds, aoi)
        ways[aoi], deleted[aoi] = roads, masks
        for hw, n in pd.Series(roads["highway"][inside]).value_counts().sort_index().items():
            k = int(next(iter(masks.values()))[inside & (roads["highway"] == hw)].sum())
            strata.append({"aoi": aoi, "highway": hw, "ways": int(n), "deleted": k})
        for s, mask in masks.items():
            drawn.append(roads.loc[mask, ["osmid", "highway"]].assign(aoi=aoi, deletion_seed=s))
    drawn = pd.concat(drawn, ignore_index=True)[["aoi", "deletion_seed", "highway", "osmid"]]
    drawn = drawn.sort_values(["aoi", "deletion_seed", "highway", "osmid"], ignore_index=True)
    out = results_dir() / m.name
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(strata).to_csv(out / "strata.csv", index=False, lineterminator="\n")
    drawn.to_csv(out / "deleted_ways.csv", index=False, lineterminator="\n")
    digest = hashlib.sha256(drawn.to_csv(index=False).encode()).hexdigest()
    chips = pd.concat(chips, ignore_index=True)
    log.info("E-A6: %d chips, %d deleted ways over %d seeds", len(chips), len(drawn), len(masks))
    return Context(chips, ways, deleted, digest)


def chip_tasks(ctx: Context, edges: pd.DataFrame, mc: DictConfig) -> list[dict]:
    """Worker inputs: every test chip with its graph edges, centerlines, and nearby OSM ways."""
    from orx.data.labels import centerlines

    gt = centerlines().set_index("id")["wkb"]
    by_chip = edges.groupby("chip")["wkb"].apply(list)
    base = {k: float(mc[k]) for k in ("buffer_m", "tolerance_m", "min_length_m")}
    base["far_m"] = float(mc.get("far_m") or base["buffer_m"])
    tasks = []
    for aoi, foot in ctx.chips.groupby("aoi", sort=True):
        ways = ctx.ways[aoi]
        tree = shapely.STRtree(ways.geometry.to_numpy())
        for row in foot.itertuples():
            near = np.sort(tree.query(shapely.buffer(row.geometry, base["buffer_m"] + 1.0)))
            far = np.sort(tree.query(shapely.buffer(row.geometry, base["far_m"] + 1.0)))
            tasks.append(
                base
                | {
                    "id": row.id,
                    "valid_km2": float(row.valid_km2),
                    "edges": by_chip.get(row.id, []),
                    "gt": gt[row.id],
                    "ways": ways.geometry.iloc[near].to_wkb().to_numpy(),
                    "highway": ways["highway"].iloc[near].to_numpy(),
                    "deleted": {s: d[near] for s, d in ctx.deleted[aoi].items()},
                    "far_ways": ways.geometry.iloc[far].to_wkb().to_numpy(),
                }
            )
    return tasks


def missing(
    cfg: DictConfig, seed: int, m: DictConfig, ctx: Context, force: bool = False, workers=None
) -> dict:
    """E-A6 for one run: conflate its M7 graph against every deletion of `ctx`."""
    from orx.evaluate import _map
    from orx.train import run_dir
    from orx.vectorize import read_edges, vectorize

    mc = m.missing
    run = run_dir(cfg, seed)
    stem = f"{mc.target}_{mc.ckpt}"
    out_json = run / f"missing_{stem}.json"
    gpkg = vectorize(cfg, seed, mc.target, mc.ckpt, m7=True, workers=workers)
    graph_key = json.loads(gpkg.with_suffix(".json").read_text())
    key = {
        "missing": OmegaConf.to_container(mc, resolve=True),
        "deletions": ctx.digest,
        "graph": graph_key,
    }
    if out_json.is_file() and not force and json.loads(out_json.read_text())["key"] == key:
        log.info("skip: %s exists", out_json)
        return json.loads(out_json.read_text())
    edges = read_edges(gpkg)
    unknown = set(edges["chip"]) - set(ctx.chips["id"])
    if unknown:
        raise KeyError(f"{len(unknown)} graph chips are not E-A6 test chips")
    results = _map(chip_missing, chip_tasks(ctx, edges, mc), workers)
    rows = pd.DataFrame([r for res in results for r in res["rows"]])
    rows.to_csv(run / f"missing_{stem}_chips.csv", index=False, lineterminator="\n")
    classes = pd.DataFrame([r for res in results for r in res["classes"]])
    classes.to_csv(run / f"missing_{stem}_classes.csv", index=False, lineterminator="\n")
    aoi_of = ctx.chips.set_index("id")["aoi"]
    crs_of = ctx.chips.groupby("aoi")["crs"].first()
    for s in mc.deletion_seeds:
        frames = []
        for aoi in sorted(crs_of.index):
            c = [
                {"highway": "road", "chip": res["id"], "piece": x["piece"], "wkb": x["wkb"]}
                for res in results
                if aoi_of[res["id"]] == aoi
                for x in res["candidates"]
                if x["deletion_seed"] == int(s)
            ]
            if not c:
                continue
            gdf = gpd.GeoDataFrame(
                pd.DataFrame(c).drop(columns="wkb"),
                geometry=shapely.from_wkb([x["wkb"] for x in c]),
                crs=crs_of[aoi],
            )
            gdf["length_m"] = gdf.geometry.length.round(1)
            frames.append(gdf.to_crs(4326))
        path = run / f"candidates_{stem}_del{int(s)}.geojson"
        path.unlink(missing_ok=True)
        if frames:
            pd.concat(frames, ignore_index=True).to_file(path, driver="GeoJSON", RFC7946="YES")
    pooled = {
        "precision": rows["cand_match_m"].sum() / rows["cand_m"].sum(),
        "recall_deleted": rows["deleted_match_m"].sum() / rows["deleted_m"].sum(),
        "recall_absent": rows["absent_match_m"].sum() / rows["absent_m"].sum(),
    }
    out = {"name": cfg.name, "seed": seed, "key": key, **{k: float(v) for k, v in pooled.items()}}
    out_json.write_text(json.dumps(out, indent=2))
    log.info("E-A6 %s seed %d: %s", cfg.name, seed, pooled)
    return out


def run_matrix(m: DictConfig, force: bool = False, workers: int | None = None) -> list[str]:
    """The `missing` stage of `orx ablate`: E-A6 for every run of the matrix."""
    from orx.ablate import runs
    from orx.config import load_config

    ctx = context(m)
    failed = []
    for exp, seed in runs(m):
        try:
            missing(load_config(exp), seed, m, ctx, force=force, workers=workers)
        except Exception:
            log.exception("missing failed: %s seed %d", exp, seed)
            failed.append(f"missing {exp} seed {seed}")
    return failed


# Outcome: numerator column, denominator column, scale, and digits of the report.
OUTCOMES = {
    "Precision": ("cand_match_m", "cand_m", 1.0, 3),
    "Recall of deleted roads": ("deleted_match_m", "deleted_m", 1.0, 3),
    "Recall of absent roads": ("absent_match_m", "absent_m", 1.0, 3),
    "Candidate pieces per km²": ("n_pieces", "valid_km2", 1.0, 1),
    "Candidate km per km²": ("cand_m", "valid_km2", 1e-3, 2),
}


def split_outcomes(m: DictConfig) -> dict:
    """Outcomes of the absent roads split at `far_m` (exploratory), in the format of `OUTCOMES`."""
    buf = float(m.missing.buffer_m)
    far = float(m.missing.get("far_m") or buf)
    return {
        f"Recall of absent roads {buf:g} to {far:g} m from OSM": (
            "absent_near_match_m",
            "absent_near_m",
            1.0,
            3,
        ),
        f"Recall of absent roads beyond {far:g} m from OSM": (
            "absent_far_match_m",
            "absent_far_m",
            1.0,
            3,
        ),
    }


def load_runs(m: DictConfig, kind: str = "chips") -> pd.DataFrame:
    """`missing_*_<kind>.csv` of every arm and seed in `results/runs`, with `arm`, `seed`, `aoi`,
    and `block`."""
    from orx.report import chip_blocks, results_run_dir, run_name

    stem = f"{m.missing.target}_{m.missing.ckpt}"
    blocks = chip_blocks()
    frames = []
    for arm, exp in m.report.arms.items():
        for seed in m.seeds:
            path = results_run_dir(run_name(exp), int(seed)) / f"missing_{stem}_{kind}.csv"
            frames.append(pd.read_csv(path).assign(arm=arm, seed=int(seed)))
    df = pd.concat(frames, ignore_index=True)
    df["block"] = df["id"].map(blocks)
    if df["block"].isna().any():
        raise KeyError("chips without a block in results/data/chips.csv")
    df["aoi"] = df["block"].str.split("/").str[0]
    return df


def _fmt(v: float, digits: int, sign: bool = False) -> str:
    if pd.isna(v):
        return ""
    return f"{v:+.{digits}f}" if sign else f"{v:.{digits}f}"


def recovery(rows: pd.DataFrame, m: DictConfig, outcomes: dict | None = None) -> pd.DataFrame:
    """Pooled outcomes (default `OUTCOMES`) of every arm and of each other arm minus the
    reference, with CIs."""
    r = m.report
    ref, arms = r.reference, list(r.arms)
    out = []
    for name, (num, den, scale, _) in (outcomes or OUTCOMES).items():
        per_run = rows.groupby(["arm", "seed", "deletion_seed"])[[num, den]].sum()
        run_ratio = per_run[num] / per_run[den] * scale
        sums = {a: g.groupby("block")[[num, den]].sum() for a, g in rows.groupby("arm")}
        for arm in arms:
            s = sums[arm]
            low, high = block_ratio_ci(s, num, den, n_resamples=r.n_resamples, seed=r.seed)
            x = run_ratio.xs(arm)
            out.append(
                {
                    "outcome": name,
                    "arm": arm,
                    "pooled": s[num].sum() / s[den].sum() * scale,
                    "ci_low": low * scale,
                    "ci_high": high * scale,
                    "runs_mean": x.mean(),
                    "runs_sd": x.std(ddof=1),
                }
            )
        for arm in (a for a in arms if a != ref):
            a, b = sums[arm], sums[ref]
            both = pd.DataFrame({"na": a[num], "da": a[den], "nb": b[num], "db": b[den]})
            low, high = block_ratio_ci(
                both, "na", "da", ("nb", "db"), n_resamples=r.n_resamples, seed=r.seed
            )
            d = run_ratio.xs(arm) - run_ratio.xs(ref)
            out.append(
                {
                    "outcome": name,
                    "arm": f"{arm} minus {ref}",
                    "pooled": (a[num].sum() / a[den].sum() - b[num].sum() / b[den].sum()) * scale,
                    "ci_low": low * scale,
                    "ci_high": high * scale,
                    "runs_mean": d.mean(),
                    "runs_sd": d.std(ddof=1),
                }
            )
    return pd.DataFrame(out)


def roads(rows: pd.DataFrame, strata: pd.DataFrame) -> pd.DataFrame:
    """Test chips, valid area, centerlines, ways, and missing roads per AOI and in total.

    The missing roads do not depend on the model, so one run gives them. Road lengths are means
    over the deletion seeds.
    """
    one = rows[(rows["arm"] == rows["arm"].iloc[0]) & (rows["seed"] == rows["seed"].iloc[0])]
    chips = one[one["deletion_seed"] == one["deletion_seed"].iloc[0]]
    cols = ["deleted_m", "absent_m", "absent_far_m"]
    per_seed = one.groupby(["aoi", "deletion_seed"])[cols].sum()
    km = per_seed.groupby("aoi").mean() / 1000
    ways = strata.groupby("aoi")[["ways", "deleted"]].sum()
    out = pd.DataFrame(
        {
            "chips": chips.groupby("aoi").size(),
            "valid_km2": chips.groupby("aoi")["valid_km2"].sum(),
            "gt_km": chips.groupby("aoi")["gt_m"].sum() / 1000,
            "ways": ways["ways"],
            "deleted_ways": ways["deleted"],
            "deleted_km": km["deleted_m"],
            "absent_km": km["absent_m"],
            "absent_far_km": km["absent_far_m"],
        }
    )
    out.loc["total"] = out.sum()
    return out.reset_index(names="aoi")


def by_class(classes: pd.DataFrame, strata: pd.DataFrame, arms: list[str]) -> pd.DataFrame:
    """Ways, deleted ways, deleted road length, and pooled recall of deleted roads per class."""
    g = classes.groupby(["highway", "arm"])[["deleted_match_m", "deleted_m"]].sum()
    recall = (g["deleted_match_m"] / g["deleted_m"]).unstack("arm").reindex(columns=arms)
    one = classes[(classes["arm"] == arms[0]) & (classes["seed"] == classes["seed"].min())]
    km = one.groupby(["highway", "deletion_seed"])["deleted_m"].sum().groupby("highway").mean()
    ways = strata.groupby("highway")[["ways", "deleted"]].sum()
    out = ways.join((km / 1000).rename("deleted_km"), how="left").join(recall, how="left")
    return out.sort_values("ways", ascending=False).reset_index(names="highway")


def per_aoi(rows: pd.DataFrame, arms: list[str]) -> pd.DataFrame:
    """Pooled precision and recall of deleted roads per AOI and arm."""
    cols = ["cand_match_m", "cand_m", "deleted_match_m", "deleted_m"]
    s = rows.groupby(["aoi", "arm"])[cols].sum()
    out = pd.DataFrame(
        {
            "precision": s["cand_match_m"] / s["cand_m"],
            "recall_deleted": s["deleted_match_m"] / s["deleted_m"],
        }
    ).unstack("arm")
    out.columns = [f"{k} {arm}" for k, arm in out.columns]
    keep = [f"{k} {arm}" for k in ("precision", "recall_deleted") for arm in arms]
    return out[keep].reset_index()


def _fmt3(v: float) -> str:
    return _fmt(v, 3)


def _recovery_table(rec: pd.DataFrame, outcomes: dict) -> str:
    from orx.data.card import md

    digits = [outcomes[o][3] for o in rec["outcome"]]
    diff = [" minus " in a for a in rec["arm"]]
    return md(
        pd.DataFrame(
            {
                "Outcome": rec["outcome"],
                "Model": rec["arm"],
                "Pooled": [
                    _fmt(v, k, s) for v, k, s in zip(rec["pooled"], digits, diff, strict=True)
                ],
                "95% CI": [
                    f"[{_fmt(lo, k)}, {_fmt(hi, k)}]"
                    for lo, hi, k in zip(rec["ci_low"], rec["ci_high"], digits, strict=True)
                ],
                "Runs, mean ± SD": [
                    f"{_fmt(mu, k, s)} ± {_fmt(sd, k)}"
                    for mu, sd, k, s in zip(
                        rec["runs_mean"], rec["runs_sd"], digits, diff, strict=True
                    )
                ],
            }
        )
    )


def tables(m: DictConfig, rec, rd, cls, aoi, split=None) -> dict[str, str]:
    """The marked E-A6 tables of `docs/report.md`. `split` holds the recovery of the absent
    roads split at `far_m`."""
    from orx.data.card import md

    arms = list(m.report.arms)
    far = float(m.missing.get("far_m") or m.missing.buffer_m)
    bodies = {}
    bodies[f"{m.name}: missing roads"] = md(
        pd.DataFrame(
            {
                "AOI": rd["aoi"].str.capitalize(),
                "Test chips": rd["chips"].map("{:,.0f}".format),
                "Valid km²": rd["valid_km2"].map("{:.1f}".format),
                "Centerline km": rd["gt_km"].map("{:,.1f}".format),
                "Ways in the test region": rd["ways"].map("{:,.0f}".format),
                "Deleted ways": rd["deleted_ways"].map("{:,.0f}".format),
                "Deleted road km": rd["deleted_km"].map("{:,.1f}".format),
                "Absent road km": rd["absent_km"].map("{:,.1f}".format),
                f"Absent road km beyond {far:g} m": rd["absent_far_km"].map("{:,.1f}".format),
            }
        )
    )
    bodies[f"{m.name}: recovery"] = _recovery_table(rec, OUTCOMES)
    if split is not None:
        bodies[f"{m.name}: absent roads by distance"] = _recovery_table(split, split_outcomes(m))
    bodies[f"{m.name}: road classes"] = md(
        pd.DataFrame(
            {
                "Road class": cls["highway"],
                "Ways in the test region": cls["ways"].map("{:,.0f}".format),
                "Deleted ways": cls["deleted"].map("{:,.0f}".format),
                "Deleted road km": cls["deleted_km"].map(lambda v: _fmt(v, 1)),
                **{f"Recall {a}": cls[a].map(_fmt3) for a in arms},
            }
        )
    )
    bodies[f"{m.name}: per AOI"] = md(
        pd.DataFrame(
            {
                "AOI": aoi["aoi"].str.capitalize(),
                **{f"Precision {a}": aoi[f"precision {a}"].map(_fmt3) for a in arms},
                **{f"Recall of deleted {a}": aoi[f"recall_deleted {a}"].map(_fmt3) for a in arms},
            }
        )
    )
    return bodies


def report(m: DictConfig, doc=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pool the E-A6 outputs of a matrix, write `results/<name>/`, and fill `docs/report.md`."""
    from orx.data.card import fill
    from orx.paths import repo_root, results_dir

    out = results_dir() / m.name
    strata = pd.read_csv(out / "strata.csv")
    rows, classes = load_runs(m, "chips"), load_runs(m, "classes")
    arms = list(m.report.arms)
    rec = recovery(rows, m)
    near = rows.assign(
        absent_near_m=rows["absent_m"] - rows["absent_far_m"],
        absent_near_match_m=rows["absent_match_m"] - rows["absent_far_match_m"],
    )
    split = recovery(near, m, split_outcomes(m))
    rd, cls, aoi = roads(rows, strata), by_class(classes, strata, arms), per_aoi(rows, arms)
    frames = {"recovery": rec, "absent": split, "roads": rd, "classes": cls, "aoi": aoi}
    for name, df in frames.items():
        df.to_csv(out / f"{name}.csv", index=False, lineterminator="\n", float_format="%.6g")
    doc = doc or repo_root() / "docs" / "report.md"
    if doc.is_file():
        text = doc.read_text(encoding="utf-8")
        bodies = tables(m, rec, rd, cls, aoi, split)
        doc.write_text(fill(text, bodies), encoding="utf-8", newline="\n")
    return rec, aoi
