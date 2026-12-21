"""Spread of the training labels and the predictions around the road centers (exploratory).

An OSM line often lies beside the road center that the imagery shows. A model trained with the
BCE estimates the probability that a pixel carries a training label. When the imagery does not
show the offset of the line, this probability depends on the distance from the road center only
through the share of training pixels at that distance that carry a label.

The `offsets` stage of `orx ablate` computes this profile for a matrix with an `offsets` section,
over the valid pixels within `offsets.max_px` of a SpaceNet centerline and by whole px of distance.
The profile of a label set is the share of road pixels. It covers the training labels of every
experiment and the label set `offsets.control` on the training chips with centerlines. The profile
of a run is its mean probability on each target in `offsets.targets` that it evaluates, from the
cached map `probs_<target>_<ckpt>.npz`. `results/<matrix>/profiles.csv` holds all profiles, and
`profiles.json` holds the settings that produced them.

The width of a profile at a level is twice the distance at which the profile falls below it.
`orx report` (`report.kind: offsets`) writes `results/<matrix>/spread.csv`, draws the profiles, and
fills the table `<matrix>: spread` of `docs/report.md`: the value at the center, the full width at
half of this value (FWHM), and the width at every threshold in `offsets.thresholds`. At a threshold,
a label set has the width of its profile, and a run has the median local width that `orx.width`
measured (`results/<report.measured>/width_units.csv`).
"""

from __future__ import annotations

import json
import logging
import math
from itertools import islice
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from omegaconf import DictConfig, OmegaConf

log = logging.getLogger(__name__)


def chip_profile(task: dict) -> np.ndarray:
    """Worker: per whole px of distance to the nearest centerline, from 0 to `max_px`, the valid
    pixels and the sum of each source of one chip, an array of shape (1 + sources, max_px + 1).

    The sources are the road pixels of the rasters in `labels`, or with `probs` the probability of
    the chip. A pixel is valid when no raster in `labels` ignores it."""
    import rasterio
    from rasterio.features import rasterize
    from scipy import ndimage

    masks = []
    for path in task["labels"]:
        with rasterio.open(path) as src:
            masks.append(src.read(1))
            transform = src.transform
    sources = [mask == 1 for mask in masks]
    if task.get("probs"):
        with np.load(task["probs"]) as z:
            sources = [z[task["id"]] / 255]
    n = task["max_px"] + 1
    lines = shapely.from_wkb(task["lines"])
    burned = rasterize(lines, out_shape=masks[0].shape, transform=transform)
    if not burned.any():  # the lines lie outside the raster
        return np.zeros((1 + len(sources), n))
    dist = np.rint(ndimage.distance_transform_edt(burned == 0)).astype(int)
    use = np.all([mask != task["ignore"] for mask in masks], axis=0) & (dist < n)
    weights = [None, *(source[use] for source in sources)]
    return np.stack([np.bincount(dist[use], w, minlength=n) for w in weights]).astype(float)


def profile(chips: list[np.ndarray], sources: list[str]) -> pd.DataFrame:
    """Pool the arrays of `chip_profile`: `share` is the mean of each source at `distance_px`."""
    total = np.sum(chips, axis=0)
    base = pd.DataFrame({"distance_px": np.arange(total.shape[1]), "pixels": total[0].astype(int)})
    share = total[1:] / np.where(total[0] > 0, total[0], np.nan)
    parts = [base.assign(source=s, share=v) for s, v in zip(sources, share, strict=True)]
    return pd.concat(parts, ignore_index=True)


def width_at(share, level: float) -> float:
    """Twice the distance at which a profile first falls below `level`, with linear interpolation
    between whole px. NaN when the profile starts below the level or never falls below it."""
    share = np.asarray(share, float)
    below = np.flatnonzero(share < level)
    if not len(below) or below[0] == 0:
        return math.nan
    i = int(below[0])
    return 2 * (i - 1 + (share[i - 1] - level) / (share[i - 1] - share[i]))


def run(m: DictConfig, force: bool = False, workers: int | None = None) -> Path:
    """The `offsets` stage: write `profiles.csv` of the matrix, unless its settings and the
    probability maps are unchanged."""
    from orx.ablate import runs
    from orx.config import data_root, load_config
    from orx.data.dataset import split_dataset
    from orx.evaluate import _map, target_config
    from orx.paths import results_dir
    from orx.train import run_dir
    from orx.width import lane_lines

    oc = m.offsets
    maps, meta = [], {}
    for exp, seed in runs(m):
        cfg = load_config(exp)
        for target in (t for t in oc.targets if t in cfg.eval.targets):
            path = run_dir(cfg, seed) / f"probs_{target}_{oc.ckpt}.npz"
            maps.append((cfg, seed, target, path))
            meta[f"{cfg.name}/seed{seed}/{target}"] = json.loads(
                path.with_suffix(".json").read_text()
            )
    key = {"offsets": OmegaConf.to_container(oc, resolve=True), "probs": meta}
    out = results_dir() / m.name / "profiles.csv"
    settings = out.with_suffix(".json")
    done = out.is_file() and settings.is_file() and not force
    if done and json.loads(settings.read_text()) == key:
        log.info("skip: %s exists", out)
        return out
    lines = {i: g["wkb"].to_numpy() for i, g in lane_lines().groupby("id", sort=False)}

    def tasks(cfg, split: str, files, **more) -> list[dict]:
        rows = split_dataset(cfg, split, train=False).rows
        base = {"ignore": int(cfg.data.ignore_index), "max_px": int(oc.max_px), **more}
        root = data_root(cfg)
        return [
            base | {"id": r.id, "lines": lines[r.id], "labels": [str(root / f) for f in files(r)]}
            for r in rows.itertuples()
            if r.id in lines  # a chip without a centerline has no distance
        ]

    def control(r) -> str:
        return f"labels/{oc.control}/{r.id}.tif"

    jobs, shared = [], {}  # a job: its sources, chips, and runs, and the columns they share
    for exp in dict.fromkeys(e for e, _ in runs(m)):
        cfg = load_config(exp)
        todo = tasks(cfg, "train", lambda r: (r.mask, control(r)))
        ident = tuple(t["labels"][0] for t in todo)
        if ident in shared:  # E-A9 trains on the labels of E-A1
            shared[ident].append(cfg.name)
            continue
        shared[ident] = [cfg.name]
        jobs.append((["training", "control"], todo, shared[ident], {"target": "train"}))
    for cfg, seed, target, path in maps:
        data_cfg, split = target_config(cfg, target)
        todo = tasks(data_cfg, split, lambda r: (control(r),), probs=str(path))
        jobs.append((["prediction"], todo, [cfg.name], {"seed": seed, "target": target}))
    chips = iter(_map(chip_profile, [t for _, todo, *_ in jobs for t in todo], workers))
    frames = []
    for sources, todo, names, columns in jobs:
        got = profile(list(islice(chips, len(todo))), sources).assign(**columns)
        frames += [got.assign(run=name) for name in names]
        log.info("offsets %s %s: %d chips", " and ".join(names), columns, len(todo))
    df = pd.concat(frames, ignore_index=True)
    df["seed"] = df["seed"].astype("Int64")  # empty for label sets
    out.parent.mkdir(parents=True, exist_ok=True)
    df = df[["run", "seed", "target", "source", "distance_px", "pixels", "share"]]
    df.to_csv(out, index=False, lineterminator="\n", float_format="%.6g")
    settings.write_text(json.dumps(key, indent=2))
    return out


def curves(m: DictConfig) -> pd.DataFrame:
    """The profiles by held-out target: the label sets of its training chips (`control` and
    `training`) and the runs of each group in `report.groups`, as the source."""
    from orx.config import load_config
    from orx.paths import results_dir
    from orx.report import run_name

    df = pd.read_csv(results_dir() / m.name / "profiles.csv")
    df = df.sort_values(["source", "distance_px"], kind="stable")
    parts = []
    for k, (group, exps) in enumerate(m.report.groups.items()):
        for exp in exps:
            own = df[df["run"] == run_name(exp)]
            for target in (t for t in m.offsets.targets if t in load_config(exp).eval.targets):
                if k == 0:  # the groups train on the same labels
                    parts.append(own[own["target"] == "train"].assign(target=target))
                runs = own[(own["target"] == target) & own["seed"].isin(list(m.seeds))]
                parts.append(runs.assign(source=group))
    return pd.concat(parts, ignore_index=True).astype({"seed": "Int64"})


def spread(m: DictConfig) -> pd.DataFrame:
    """One row per target and label set, and per target, group, and seed: the value of the profile
    at the center (`center`), its FWHM (`fwhm`), and the width at each threshold (`w<threshold>`,
    see the module docstring)."""
    from orx.paths import results_dir

    local = pd.read_csv(results_dir() / m.report.measured / "width_units.csv")
    local = local[(local["source"] == "prediction") & (local["lanes"] == "all")]
    local = local.set_index(["run", "seed", "target", "threshold"])["median"]
    levels = [float(t) for t in m.offsets.thresholds]
    rows = []
    keys = ["target", "run", "source", "seed"]
    for (target, run, source, seed), g in curves(m).groupby(keys, sort=False, dropna=False):
        share = g["share"].to_numpy()
        if pd.isna(seed):  # a label set
            widths = [width_at(share, t) for t in levels]
        else:
            widths = [local[run, seed, target, t] for t in levels]
        row = {"target": target, "source": source, "center": share[0]}
        row |= {"fwhm": width_at(share, share[0] / 2)}
        rows.append(row | {f"w{t:g}": w for t, w in zip(levels, widths, strict=True)})
        rows[-1]["seed"] = seed
    return pd.DataFrame(rows).astype({"seed": "Int64"})


def table(sp: pd.DataFrame, m: DictConfig) -> str:
    """Markdown body: one row per target and source, and the source over all targets. A cell with
    several values shows their mean ± SD. A profile that starts below a threshold has no width
    there: the cell reads `none`, or gives the number of the other values as `(n = k)`."""
    from orx.report import TITLES
    from orx.width import _cell

    levels = [f"{float(t):g}" for t in m.offsets.thresholds]
    head = ["Held out", "Source", "Value at the center", "FWHM (px)", *levels]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    blocks = [(TITLES.get(t, t), sp[sp["target"] == t]) for t in dict.fromkeys(sp["target"])]
    for name, block in [*blocks, ("All", sp)]:
        for source in ("control", "training", *m.report.groups):
            d = block[block["source"] == source]
            cells = [name, TITLES.get(source, source)]
            for col, digits in (("center", 2), ("fwhm", 1), *((f"w{t}", 1) for t in levels)):
                v = d[col].dropna()
                cell = f"{v.iloc[0]:.{digits}f}" if len(v) == 1 else _cell(v, digits)
                some = "" if len(v) == len(d) else f" (n = {len(v)})"
                cells.append("none" if v.empty else cell + some)
            lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def report(m: DictConfig, doc=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Write `results/<name>/spread.csv`, draw `figures/profiles.png` there, and fill the table
    `<name>: spread` of the report. Returns the spread and its mean per source."""
    from orx.data.card import fill
    from orx.figures import profile_lines
    from orx.paths import repo_root, results_dir

    sp = spread(m)
    path = results_dir() / m.name / "spread.csv"
    sp.to_csv(path, index=False, lineterminator="\n", float_format="%.6g")
    profile_lines(curves(m), path.parent / "figures" / "profiles.png")
    doc = doc or repo_root() / "docs" / "report.md"
    if doc.is_file():
        text = doc.read_text(encoding="utf-8")
        doc.write_text(fill(text, {f"{m.name}: spread": table(sp, m)}), "utf-8", newline="\n")
    means = sp.drop(columns=["target", "seed"]).groupby("source", sort=False).mean()
    return sp, means.reset_index()
