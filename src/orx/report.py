"""`orx report --matrix <name>`: collect run outputs into `results/` and analyze a matrix.

`collect` copies the config, run metadata, training log, and evaluation outputs of every run to
`results/runs/<run name>/seed<k>/`. `analyze` reads only `results/`, so the tables can be
recomputed without the run directories. It writes `results/<matrix>/runs.csv` (every evaluation
of every run), `results/<matrix>/summary.csv` (metrics per group and target, mean and SD over
runs), and `results/<matrix>/tests.csv` (paired tests).

Paired tests follow plan Section 8. Each tile's IoU is averaged over the runs of a group that
evaluated the target. The Wilcoxon signed-rank test runs across tiles, and Holm correction runs
over all tests of the matrix. The 95% CI of the mean tile IoU difference bootstraps block-level
means over zoom 15 blocks for SpaceNet chips and over tiles elsewhere.
"""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import DictConfig

from orx.ablate import load_matrix, runs
from orx.config import load_config
from orx.paths import results_dir, runs_dir
from orx.stats import block_ci, holm, paired_test

log = logging.getLogger(__name__)
COPY = ("config.yaml", "run.json", "done.json")


def run_name(exp: str) -> str:
    return load_config(exp).name


def results_run_dir(name: str, seed: int) -> Path:
    return results_dir() / "runs" / name / f"seed{seed}"


def collect(m: DictConfig) -> int:
    """Copy outputs of finished runs into `results/runs`. Returns the number of runs copied."""
    n = 0
    for exp, seed in runs(m):
        name = run_name(exp)
        src = runs_dir() / name / f"seed{seed}"
        if not (src / "done.json").is_file():
            continue
        dst = results_run_dir(name, seed)
        dst.mkdir(parents=True, exist_ok=True)
        for f in [*(src / c for c in COPY), *sorted(src.glob("eval_*"))]:
            if f.is_file():
                shutil.copy2(f, dst / f.name)
        logs = sorted((src / "logs").glob("version_*/metrics.csv"))
        if logs:
            frames = [pd.read_csv(p).assign(session=i) for i, p in enumerate(logs)]
            pd.concat(frames, ignore_index=True).to_csv(
                dst / "metrics.csv", index=False, lineterminator="\n"
            )
        n += 1
    return n


def tile_iou(df: pd.DataFrame) -> pd.Series:
    """Per-tile IoU; NaN for a tile without label or predicted road."""
    denom = (df["tp"] + df["fp"] + df["fn"]).replace(0, np.nan)
    return df["tp"] / denom


def chip_blocks() -> pd.Series:
    """Zoom 15 block of every SpaceNet chip id."""
    path = results_dir() / "data" / "chips.csv"
    if not path.is_file():
        return pd.Series(dtype=object)
    c = pd.read_csv(path, usecols=["id", "aoi", "tile_x", "tile_y"])
    keys = c["aoi"] + "/" + c["tile_x"].astype(str) + "/" + c["tile_y"].astype(str)
    return pd.Series(keys.to_numpy(), index=c["id"])


def _evals(names: list[str], seeds, target: str, ckpt: str) -> list[tuple[dict, pd.DataFrame]]:
    out = []
    for name in names:
        for seed in seeds:
            d = results_run_dir(name, int(seed))
            js, csv = d / f"eval_{target}_{ckpt}.json", d / f"eval_{target}_{ckpt}_tiles.csv"
            if js.is_file() and csv.is_file():
                out.append((json.loads(js.read_text()), pd.read_csv(csv, dtype={"id": str})))
    return out


def summary(m: DictConfig) -> pd.DataFrame:
    r = m.report
    rows = []
    for group, exps in r.groups.items():
        names = [run_name(e) for e in exps]
        for target in r.targets:
            evals = _evals(names, m.seeds, target, r.ckpt)
            if not evals:
                continue
            s = pd.DataFrame([e for e, _ in evals])
            row = {"group": group, "target": target, "n_runs": len(s), "n_tiles": s.n_tiles.max()}
            for k in r.metrics:
                row[f"{k}_mean"] = s[k].mean()
                row[f"{k}_sd"] = s[k].std(ddof=1) if len(s) > 1 else np.nan
            ref = r.get("reference", {}).get("iou", {}).get(group, {})
            row["reference_iou"] = ref.get(target, np.nan)
            rows.append(row)
    return pd.DataFrame(rows)


def per_tile(names: list[str], seeds, target: str, ckpt: str) -> pd.Series:
    """Tile IoU averaged over all runs that evaluated `target`, indexed by tile id."""
    evals = _evals(names, seeds, target, ckpt)
    if not evals:
        return pd.Series(dtype=float)
    stacked = pd.concat([df.set_index("id").pipe(tile_iou) for _, df in evals], axis=1)
    return stacked.mean(axis=1, skipna=True)


def tests(m: DictConfig) -> pd.DataFrame:
    r = m.report
    blocks = chip_blocks()
    rows = []
    for t in r.tests:
        a_names = [run_name(e) for e in r.groups[t.a]]
        b_names = [run_name(e) for e in r.groups[t.b]]
        for target in t.on:
            a = per_tile(a_names, m.seeds, target, r.ckpt)
            b = per_tile(b_names, m.seeds, target, r.ckpt)
            ids = a.index.intersection(b.index)
            if ids.empty:
                continue
            res = paired_test(a[ids].to_numpy(), b[ids].to_numpy())
            d = (a[ids] - b[ids]).to_numpy()
            blk = np.array([blocks.get(i, i) for i in ids], dtype=object)
            ok = np.isfinite(d)
            low, high = block_ci(d[ok], blk[ok], seed=int(r.get("seed", 0)))
            rows.append(
                {
                    "a": t.a,
                    "b": t.b,
                    "target": target,
                    "n_tiles": len(ids),
                    "n_blocks": len(set(blk[ok])),
                    **res,
                    "ci_low": low,
                    "ci_high": high,
                }
            )
    df = pd.DataFrame(rows)
    if not df.empty:
        df["p_holm"] = holm(df["p"].to_numpy())
        df["supported"] = (df["p_holm"] < r.alpha) & (df["r_rb"] > 0)
    return df


def per_run(m: DictConfig) -> pd.DataFrame:
    """Every evaluation summary of the matrix runs in `results/runs`, one row per run and target."""
    rows = []
    for exp, seed in runs(m):
        d = results_run_dir(run_name(exp), seed)
        for js in sorted(d.glob(f"eval_*_{m.report.ckpt}.json")):
            rows.append(json.loads(js.read_text()))
    return pd.DataFrame(rows)


def analyze(m: DictConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    out = results_dir() / m.name
    out.mkdir(parents=True, exist_ok=True)
    per_run(m).to_csv(out / "runs.csv", index=False, lineterminator="\n", float_format="%.6g")
    s, t = summary(m), tests(m)
    s.to_csv(out / "summary.csv", index=False, lineterminator="\n", float_format="%.6g")
    t.to_csv(out / "tests.csv", index=False, lineterminator="\n", float_format="%.6g")
    return s, t


def run(name: str | Path, copy: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    m = load_matrix(name)
    if copy:
        log.info("collected %d runs into %s", collect(m), results_dir() / "runs")
    return analyze(m)
