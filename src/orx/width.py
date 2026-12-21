"""Local width of the predicted roads by lane count and threshold (exploratory).

The OSM arm of E-A1 trained on 3 m lines and predicted roads 1.7 to 2.7 times as wide as the test
labels (`docs/progress.md`, Phase 2 open issue 3). The `width` stage of `orx ablate` measures the
local width of the predicted roads of every run of a matrix with a `width` section. It reads the
cached probability maps (`probs_<target>_<ckpt>.npz`) of each target in `width.targets` that the
run evaluates, so it needs no inference. At each threshold in `width.thresholds`, the skeleton of
the predicted mask on valid pixels gives one width per skeleton pixel: a skeleton pixel at distance
d px from the background lies on a road 2d - 1 px wide. With `width.thresholds: tuned`, each run has
one threshold, the one that `orx.evaluate.tune_threshold` chose for it. A skeleton pixel within
`max_dist_m` of a SpaceNet centerline takes the lane count (`lane_number`) of the nearest
centerline, binned by `width.lanes`, whose last bin holds that count and more. The same estimator
measures the test label set `width.label` as a reference.

Each run writes `width_<target>_<ckpt>.csv` with the skeleton pixel count and the quartiles and
mean of the width per source, threshold, and lane bin, `width_<target>_<ckpt>_probs.csv` with the
histogram of the 8-bit probabilities of its valid pixels, and `width_<target>_<ckpt>.json` with the
settings that produced both. The bin `all` holds every skeleton pixel near a centerline, and
`skeleton` counts all skeleton pixels of the source. `orx report` (`report.kind: width`) averages
the medians over the runs and targets of each group in `report.groups` and fills the table
`<matrix>: width` of `docs/report.md`. It also fills `<matrix>: probabilities` with the share of
the predicted road pixels (probability above 0.5) that exceed each level in `width.levels`.
"""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from omegaconf import DictConfig, OmegaConf

from orx.metrics import first_above

log = logging.getLogger(__name__)

UNKNOWN = 255  # burn value of a centerline without a usable lane count
QUANTILES = (0.25, 0.5, 0.75)


def lane_lines(force: bool = False) -> pd.DataFrame:
    """SpaceNet centerlines with their lane counts, one row per labeled line of every chip.

    Cached as `lane_lines.parquet` in the Track A root. Columns: `id`, `lanes` (the integer
    `lane_number` of the line, -1 when it is missing or below 1), and `wkb`, a 2D line in the
    chip's projected CRS.
    """
    import geopandas as gpd

    from orx.config import load_data_config
    from orx.data.spacenet import raw_dir
    from orx.data.tiles import chip_index
    from orx.paths import data_dir

    cfg = load_data_config("spacenet")
    root = data_dir() / cfg.root
    path = root / "lane_lines.parquet"
    if path.is_file() and not force:
        return pd.read_parquet(path)
    table = gpd.read_parquet(root / "processed.parquet")
    rows = []
    for aoi, chips in table.groupby("aoi", sort=True):
        crs = chips["crs"].iloc[0]
        labels = chip_index(aoi, zoom=cfg.tile_filter.zoom).set_index("id")["raw_label"]
        for cid in chips["id"]:
            label = labels.get(cid)
            if not isinstance(label, str):  # NaN for chips without labels
                continue
            gdf = gpd.read_file(raw_dir() / label)
            if gdf.empty:
                continue
            if gdf.crs is None:
                gdf = gdf.set_crs("EPSG:4326")
            gdf = gdf[~(gdf.geometry.is_empty | gdf.geometry.isna())].to_crs(crs)
            raw = gdf["lane_number"] if "lane_number" in gdf else pd.Series(np.nan, gdf.index)
            lanes = pd.to_numeric(raw, errors="coerce").fillna(-1).astype(int)
            lanes = lanes.where(lanes >= 1, -1)
            geoms = shapely.force_2d(np.asarray(gdf.geometry.values, dtype=object))
            rows += [
                {"id": cid, "lanes": int(n), "wkb": shapely.to_wkb(g)}
                for g, n in zip(geoms, lanes, strict=True)
            ]
    out = pd.DataFrame(rows, columns=["id", "lanes", "wkb"])
    out = out.sort_values("id", kind="stable", ignore_index=True)
    out.to_parquet(path, index=False)
    log.info("lane lines: %d lines on %d chips", len(out), out["id"].nunique())
    return out


def lane_codes(lanes: np.ndarray, bins) -> np.ndarray:
    """Burn values of lines with lane counts `lanes`: 1 + the index of the bin in `bins` (sorted
    lower bounds; the last bin is open), and `UNKNOWN` for counts below 1."""
    lanes = np.asarray(lanes, dtype=int)
    bins = np.asarray(bins, dtype=int)
    out = np.full(lanes.shape, UNKNOWN, np.uint8)
    known = lanes >= max(1, int(bins[0]))
    out[known] = np.searchsorted(bins, lanes[known], side="right")
    return out


def bin_names(bins) -> list[str]:
    """Display names of lane bins: `1`, `2`, ..., and `<last> or more`."""
    bins = [int(b) for b in bins]
    names = []
    for i, b in enumerate(bins):
        if i == len(bins) - 1:
            names.append(f"{b} or more")
        elif bins[i + 1] == b + 1:
            names.append(str(b))
        else:
            names.append(f"{b} to {bins[i + 1] - 1}")
    return names


def chip_width(task: dict) -> dict:
    """Worker: the local widths of one chip's predictions and label, keyed by (source,
    threshold, lane bin), with the bin `all` for every skeleton pixel near a centerline,
    `skeleton` for all skeleton pixels, and `hist`, the histogram of the 8-bit probabilities of
    the valid pixels. The label's threshold is None, which survives pickling."""
    import rasterio
    from rasterio.features import rasterize
    from scipy import ndimage
    from skimage.morphology import skeletonize

    with rasterio.open(task["label"]) as src:
        label, transform = src.read(1), src.transform
    with np.load(task["probs"]) as z:
        prob = z[task["id"]]
    if prob.shape != label.shape:
        raise ValueError(f"{task['id']}: probabilities {prob.shape} and label {label.shape} differ")
    valid = label != task["ignore"]
    k = len(task["bins"])
    burned = np.zeros(label.shape, np.uint8)
    if len(task["lines"]):
        codes = lane_codes(task["lanes"], task["bins"]).tolist()
        lines = shapely.from_wkb(task["lines"])
        rasterize(zip(lines, codes, strict=True), out=burned, transform=transform, all_touched=True)
    near = np.zeros(label.shape, np.uint8)
    if burned.any():
        dist, (iy, ix) = ndimage.distance_transform_edt(burned == 0, return_indices=True)
        near = np.where(dist <= task["max_dist_px"], burned[iy, ix], 0).astype(np.uint8)
    masks = {("label", None): (label == 1) & valid}
    for t in task["thresholds"]:
        masks["prediction", float(t)] = (prob > t * 255) & valid
    widths, skeleton = {}, {}
    for (source, t), mask in masks.items():
        skel = skeletonize(mask)
        w = (2 * ndimage.distance_transform_edt(mask)[skel] - 1).astype(np.float32)
        b = near[skel]
        skeleton[source, t] = int(skel.sum())
        widths[source, t, "all"] = w[b > 0]
        for i in range(k):
            widths[source, t, i] = w[b == i + 1]
    hist = np.bincount(prob[valid], minlength=256)
    return {"id": task["id"], "widths": widths, "skeleton": skeleton, "hist": hist}


def summarize(results: list[dict], bins, target: str) -> pd.DataFrame:
    """Pool the chip widths of one run and target into rows of quartiles and means."""
    names = bin_names(bins)
    parts, skeleton = defaultdict(list), defaultdict(int)
    for r in results:
        for key, w in r["widths"].items():
            parts[key].append(w)
        for key, n in r["skeleton"].items():
            skeleton[key] += n
    rows = []
    for source, t in skeleton:
        for b in [*range(len(names)), "all"]:
            got = parts.get((source, t, b), [])
            w = np.concatenate(got) if got else np.empty(0, np.float32)
            q = np.quantile(w, QUANTILES) if len(w) else [np.nan] * len(QUANTILES)
            rows.append(
                {
                    "target": target,
                    "source": source,
                    "threshold": t,
                    "lanes": names[b] if b != "all" else "all",
                    "pixels": len(w),
                    "skeleton": skeleton[source, t],
                    "q25": q[0],
                    "median": q[1],
                    "q75": q[2],
                    "mean": float(w.mean()) if len(w) else np.nan,
                }
            )
    return pd.DataFrame(rows)


def histogram(results: list[dict], target: str) -> pd.DataFrame:
    """The summed probability histogram of one run and target: `value` (0 to 255) and `pixels`."""
    hist = np.sum([r["hist"] for r in results], axis=0) if results else np.zeros(256, np.int64)
    return pd.DataFrame({"target": target, "value": np.arange(256), "pixels": hist})


def column(t) -> str:
    """The table column of a threshold: its value, or `tuned`."""
    return "tuned" if t == "tuned" else f"{float(t):g}"


def columns(wc: DictConfig) -> list[str]:
    """The threshold columns of a `width` section."""
    return ["tuned"] if wc.thresholds == "tuned" else [column(t) for t in wc.thresholds]


def run_thresholds(wc: DictConfig, run: Path) -> list[float]:
    """The thresholds of one run: `width.thresholds`, or the tuned threshold of the run."""
    if wc.thresholds != "tuned":
        return [float(t) for t in wc.thresholds]
    return [json.loads((run / f"threshold_val_{wc.ckpt}.json").read_text())["threshold"]]


def settings(wc: DictConfig) -> dict:
    """The settings of a `width` section that change a run's output."""
    keys = ("label", "thresholds", "max_dist_m", "lanes")
    return {k: OmegaConf.to_container(wc, resolve=True)[k] for k in keys}


def measure(
    cfg: DictConfig,
    seed: int,
    target: str,
    wc: DictConfig,
    lines: dict,
    force: bool = False,
    workers: int | None = None,
) -> Path:
    """Write `width_<target>_<ckpt><tag>.csv` of one run; skip it when its settings are unchanged.

    `tag` is `width.tag` (default empty). A tag keeps the outputs of other settings apart.
    `lines` maps a chip id to its centerlines (WKB) and lane counts, as from `lane_lines`.
    """
    from orx.config import data_root
    from orx.data.dataset import split_dataset
    from orx.evaluate import _map, target_config
    from orx.train import run_dir

    run = run_dir(cfg, seed)
    stem = f"{target}_{wc.ckpt}"
    out = f"width_{stem}{wc.get('tag') or ''}"
    out_csv, out_json, out_hist = run / f"{out}.csv", run / f"{out}.json", run / f"{out}_probs.csv"
    probs, meta = run / f"probs_{stem}.npz", run / f"probs_{stem}.json"
    if not (probs.is_file() and meta.is_file()):
        raise FileNotFoundError(f"{probs}: run `orx eval --target {target}` first")
    thresholds = run_thresholds(wc, run)
    key = {"width": settings(wc), "probs": json.loads(meta.read_text())}
    if wc.thresholds == "tuned":
        key["tuned"] = thresholds
    done = out_csv.is_file() and out_hist.is_file() and out_json.is_file() and not force
    if done and json.loads(out_json.read_text()) == key:
        log.info("skip: %s exists", out_csv)
        return out_csv
    data_cfg, split = target_config(cfg, target)
    ids = sorted(split_dataset(data_cfg, split, train=False).rows["id"].astype(str))
    with np.load(probs) as z:
        cached = sorted(z.files)
    if cached != ids:
        raise KeyError(f"{probs} holds {len(cached)} tiles, and the target has {len(ids)}")
    root = data_root(data_cfg) / "labels" / str(wc.label)
    empty = (np.empty(0, dtype=object), np.empty(0, dtype=int))
    base = {
        "probs": str(probs),
        "ignore": int(data_cfg.data.ignore_index),
        "bins": [int(b) for b in wc.lanes],
        "thresholds": thresholds,
        "max_dist_px": float(wc.max_dist_m) / float(data_cfg.data.gsd_m),
    }
    tasks = []
    for i in ids:
        wkb, lanes = lines.get(i, empty)
        label = str(root / f"{i}.tif")
        tasks.append(base | {"id": i, "label": label, "lines": wkb, "lanes": lanes})
    results = _map(chip_width, tasks, workers)
    df = summarize(results, wc.lanes, target)
    df.to_csv(out_csv, index=False, lineterminator="\n", float_format="%.6g")
    histogram(results, target).to_csv(out_hist, index=False, lineterminator="\n")
    out_json.write_text(json.dumps(key, indent=2))
    log.info("width %s seed %d %s: %d tiles", cfg.name, seed, target, len(ids))
    return out_csv


def run_matrix(m: DictConfig, force: bool = False, workers: int | None = None) -> list[str]:
    """The `width` stage: measure every run of `m` on the targets of `width.targets` that it
    evaluates. Returns the failed steps."""
    from orx.ablate import runs
    from orx.config import load_config

    wc = m.width
    table = lane_lines()
    lines = {
        cid: (g["wkb"].to_numpy(), g["lanes"].to_numpy())
        for cid, g in table.groupby("id", sort=False)
    }
    failed = []
    for exp, seed in runs(m):
        cfg = load_config(exp)
        for target in (t for t in wc.targets if t in cfg.eval.targets):
            try:
                measure(cfg, seed, target, wc, lines, force=force, workers=workers)
            except Exception:
                log.exception("width failed: %s seed %d target %s", exp, seed, target)
                failed.append(f"width {exp} seed {seed} {target}")
    return failed


def load_runs(m: DictConfig, suffix: str = "") -> pd.DataFrame:
    """`width_<target>_<ckpt><tag><suffix>.csv` of every group, run, seed, and target in
    `results/runs`, with `tag` from `width.tag`. The width tables (no suffix) gain the column
    `column`: `label` or the threshold."""
    from orx.config import load_config
    from orx.report import results_run_dir, run_name

    wc = m.width
    frames = []
    for group, exps in m.report.groups.items():
        for exp in exps:
            name, targets = run_name(exp), load_config(exp).eval.targets
            for seed in m.seeds:
                for target in (t for t in wc.targets if t in targets):
                    stem = f"width_{target}_{wc.ckpt}{wc.get('tag') or ''}{suffix}.csv"
                    path = results_run_dir(name, int(seed)) / stem
                    df = pd.read_csv(path).assign(group=group, run=name, seed=int(seed))
                    frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    if "source" in df:
        labels = "tuned" if wc.get("thresholds") == "tuned" else df["threshold"].map(column)
        df["column"] = np.where(df["source"] == "label", "label", labels)
    return df


def shares(hist: pd.DataFrame, levels) -> pd.DataFrame:
    """Per unit (group, run, seed, target): the share of the predicted road pixels (probability
    above 0.5) that exceed each level (`above_<level>`), and the highest probability."""
    keys = ["group", "run", "seed", "target"]
    rows = []
    for key, g in hist.groupby(keys, sort=False):
        h = g.sort_values("value")["pixels"].to_numpy()
        road = h[first_above(0.5) :].sum()
        row = dict(zip(keys, key, strict=True))
        for level in (float(x) for x in levels):
            row[f"above_{level:g}"] = h[first_above(level) :].sum() / road if road else np.nan
        nonzero = np.flatnonzero(h)
        row["highest"] = nonzero[-1] / 255 if len(nonzero) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def _at(col: str) -> str:
    return "the tuned threshold" if col == "tuned" else col


def _cell(values: pd.Series, digits: int) -> str:
    return f"{values.mean():.{digits}f} ± {np.nan_to_num(values.std()):.{digits}f}"


def prob_table(sh: pd.DataFrame, m: DictConfig) -> str:
    """Markdown body: one row per group and target with the shares of `shares` and the highest
    probability, mean ± SD over the seeds."""
    from orx.report import TITLES

    levels = [float(x) for x in m.width.levels]
    head = ["Group", "Target", *(f"Above {x:g}" for x in levels), "Highest probability"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    groups = dict(list(sh.groupby(["group", "target"], sort=False)))
    for group in m.report.groups:
        for target in m.width.targets:
            d = groups.get((group, target))
            if d is None:
                continue
            cells = [TITLES.get(group, group), TITLES.get(target, target)]
            cells += [_cell(d[f"above_{x:g}"], 2) for x in levels]
            cells.append(_cell(d["highest"], 3))
            lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def aggregate(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Mean, SD, and count over units (run, seed, target) of the medians and pixel counts.
    `measured` counts the units with a median, that is, with skeleton pixels in the bin."""
    g = df.groupby([*by, "column", "lanes"], sort=False)
    return g.agg(
        units=("median", "size"),
        measured=("median", "count"),
        median_mean=("median", "mean"),
        median_sd=("median", "std"),
        pixels_mean=("pixels", "mean"),
        skeleton_mean=("skeleton", "mean"),
    ).reset_index()


def table(agg: pd.DataFrame, m: DictConfig) -> str:
    """Markdown body: one row per group and lane bin, the label width and the predicted width
    at each threshold (mean ± SD of the medians over units, in px), and the skeleton pixels near
    centerlines at the first and the last threshold (mean over units). A width cell averages the
    units with skeleton pixels in the bin, adds their count as `(n = k)` when some units have
    none, and reads `none` when no unit has any."""
    from orx.report import TITLES

    wc, cols = m.width, columns(m.width)
    ends = list(dict.fromkeys((cols[0], cols[-1])))
    names = {c: "Tuned threshold" if c == "tuned" else c for c in cols}
    counts = [f"Skeleton pixels at {_at(c)}" for c in ends]
    head = ["Group", "Lanes", *counts, "Label", *names.values()]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    idx = agg.set_index(["group", "column", "lanes"]).sort_index()
    for group in m.report.groups:
        for lanes in [*bin_names(wc.lanes), "all"]:
            cells = [TITLES.get(group, group), "All" if lanes == "all" else lanes]
            for c in ends:
                cells.append(f"{idx.loc[(group, c, lanes), 'pixels_mean']:,.0f}")
            for c in ["label", *cols]:
                r = idx.loc[(group, c, lanes)]
                if r.measured == 0:
                    cells.append("none")
                    continue
                cell = f"{r.median_mean:.1f} ± {np.nan_to_num(r.median_sd):.1f}"
                n = int(r.measured)
                cells.append(cell if n == int(r.units) else f"{cell} (n = {n})")
            lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def compare(m: DictConfig, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """t-tests of `report.compare` (docs/preregistration.md): group `a` minus group `b`, with Holm
    correction over the outcomes. The runs are paired by target and seed (E-A9), or independent
    with `paired: false` (E-A7, Welch's t-test).

    The outcome `width` is the median local width of a run at `compare.threshold` in the lane bin
    `all`, from `df` (`load_runs`). Each entry of `compare.metrics` maps an evaluation metric to
    its targets and reads `eval_<target>_<ckpt>.json` of the runs in `results/runs`, with
    `compare.ckpt` (default `width.ckpt`, or `<ckpt>_<tag>` for tagged outputs). A pair that lacks
    a value of either group is dropped and counted, and so is a run without a value when the runs
    are independent. Returns the tests and the values."""
    from orx.config import load_config
    from orx.report import results_run_dir, run_name
    from orx.stats import holm, run_test

    c = m.report.compare
    paired, ckpt = bool(c.get("paired", True)), c.get("ckpt") or m.width.ckpt
    sel = df[(df["column"] == column(c.threshold)) & (df["lanes"] == "all")]
    keys = ["outcome", "group", "run", "target", "seed"]
    rows = [("width", r.group, r.run, r.target, int(r.seed), r.median) for r in sel.itertuples()]
    for metric, targets in (c.get("metrics") or {}).items():
        for group, exps in m.report.groups.items():
            for exp in exps:
                name, own = run_name(exp), load_config(exp).eval.targets
                for target in (t for t in targets if t in own):
                    for seed in (int(s) for s in m.seeds):
                        path = results_run_dir(name, seed) / f"eval_{target}_{ckpt}.json"
                        value = json.loads(path.read_text())[metric] if path.is_file() else np.nan
                        rows.append((str(metric), group, name, target, seed, value))
    values = pd.DataFrame(rows, columns=[*keys, "value"])
    wide = values.pivot(index=["outcome", "target", "seed"], columns="group", values="value")
    tests = []
    for outcome in dict.fromkeys(values["outcome"]):
        pairs = wide.loc[outcome].reindex(columns=[c.a, c.b])
        if paired:
            ok = pairs.notna().all(axis=1)
            a, b = pairs.loc[ok, c.a].to_numpy(float), pairs.loc[ok, c.b].to_numpy(float)
            counts = {"pairs": int(ok.sum()), "dropped": int((~ok).sum())}
        else:
            a, b = (pairs[g].dropna().to_numpy(float) for g in (c.a, c.b))
            dropped = int(pairs.isna().sum().sum())
            counts = {"runs_a": a.size, "runs_b": b.size, "dropped": dropped}
        res = run_test(a, b, paired=paired)
        if paired:
            sd = (a - b).std(ddof=1) if a.size > 1 else np.nan
        else:
            sd = np.sqrt((res["sd_a"] ** 2 + res["sd_b"] ** 2) / 2)
        tests.append(
            {
                "outcome": outcome,
                "a": c.a,
                "b": c.b,
                **counts,
                "mean_a": a.mean() if a.size else np.nan,
                "mean_b": b.mean() if b.size else np.nan,
                **{k: res[k] for k in ("mean_diff", "ci_low", "ci_high", "t", "df", "p")},
                "dz" if paired else "d": res["mean_diff"] / sd if sd > 0 else np.nan,
            }
        )
    out = pd.DataFrame(tests)
    out["p_holm"] = holm(out["p"].to_numpy(), float(c.get("alpha", 0.05)))
    return out, values


def _outcome(outcome: str, m: DictConfig) -> tuple[str, int]:
    """Display name and decimals of a comparison outcome."""
    if outcome == "width":
        return f"Median width at {_at(column(m.report.compare.threshold))} (px)", 2
    return {"iou": "Pooled IoU"}.get(outcome, outcome), 3


def compare_table(tests: pd.DataFrame, m: DictConfig) -> str:
    """Markdown body: one row per outcome with the group means, the mean difference with its
    95% CI, t, df, the Holm-adjusted p, and d_z of paired or d of independent runs."""
    from orx.report import TITLES, _p

    c = m.report.compare
    a, b = TITLES.get(c.a, c.a), TITLES.get(c.b, c.b)
    paired = "pairs" in tests
    n, d = ("Pairs", "d_z") if paired else ("Runs", "d")
    head = ["Outcome", n, a, b, "Difference [95% CI]", "t", "df", "p (Holm)", d]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in tests.itertuples():
        name, k = _outcome(r.outcome, m)
        n = str(r.pairs) if paired else f"{r.runs_a} vs {r.runs_b}"
        cells = [name, n, f"{r.mean_a:.{k}f}", f"{r.mean_b:.{k}f}"]
        cells.append(f"{r.mean_diff:.{k}f} [{r.ci_low:.{k}f}, {r.ci_high:.{k}f}]")
        df = f"{r.df:.{0 if paired else 1}f}"
        cells += [f"{r.t:.2f}", df, _p(r.p_holm), f"{r.dz if paired else r.d:.2f}"]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def compare_targets(values: pd.DataFrame, m: DictConfig) -> str:
    """Markdown body: one row per city with each outcome of each group, mean ± SD over seeds.
    A width target and a metric target with the same title share a row."""
    from orx.report import TITLES

    c = m.report.compare
    v = values.assign(city=values["target"].map(lambda x: TITLES.get(x, x)))
    outcomes = list(dict.fromkeys(v["outcome"]))
    head = ["Target"]
    for outcome in outcomes:
        name = _outcome(outcome, m)[0]
        head += [f"{name}, {TITLES.get(g, g)}" for g in (c.a, c.b)]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    groups = dict(list(v.groupby(["city", "outcome", "group"], sort=False)))
    for city in dict.fromkeys(v["city"]):
        cells = [city]
        for outcome in outcomes:
            k = _outcome(outcome, m)[1]
            for g in (c.a, c.b):
                d = groups.get((city, outcome, g))
                cells.append("" if d is None else _cell(d["value"], k))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def report(m: DictConfig, doc=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Write `results/<name>/width_units.csv`, `width.csv` (per group), `width_targets.csv` (per
    group and target), and `probabilities.csv` (per unit), and fill the tables `<name>: width` and
    `<name>: probabilities` of `docs/report.md`. With `report.compare`, also write
    `comparison.csv` and `comparison_values.csv` and fill `<name>: comparison` and
    `<name>: comparison by target`. The compute table of Track A (`phase3: compute`) is filled
    from `results/phase3/compute.csv`."""
    from orx.data.card import fill
    from orx.paths import repo_root, results_dir
    from orx.report import compute_table

    out = results_dir() / m.name
    out.mkdir(parents=True, exist_ok=True)
    df = load_runs(m)
    sh = shares(load_runs(m, "_probs"), m.width.levels)
    pooled, targets = aggregate(df, ["group"]), aggregate(df, ["group", "target"])
    cols = ["group", "run", "seed", "target", "source", "threshold", "lanes"]
    rest = [c for c in df.columns if c not in (*cols, "column")]
    df[cols + rest].to_csv(
        out / "width_units.csv", index=False, lineterminator="\n", float_format="%.6g"
    )
    frames = {"width": pooled, "width_targets": targets, "probabilities": sh}
    if m.report.get("compare"):
        tests, values = compare(m, df)
        frames |= {"comparison": tests, "comparison_values": values}
    for name, frame in frames.items():
        frame.to_csv(out / f"{name}.csv", index=False, lineterminator="\n", float_format="%.6g")
    doc = doc or repo_root() / "docs" / "report.md"
    if doc.is_file():
        text = doc.read_text(encoding="utf-8")
        body = {
            f"{m.name}: width": table(pooled, m),
            f"{m.name}: probabilities": prob_table(sh, m),
        }
        if m.report.get("compare"):
            body[f"{m.name}: comparison"] = compare_table(tests, m)
            body[f"{m.name}: comparison by target"] = compare_targets(values, m)
        compute = compute_table(results_dir() / "phase3" / "compute.csv")
        if compute:
            body["phase3: compute"] = compute
        doc.write_text(fill(text, body), encoding="utf-8", newline="\n")
    return pooled, targets
