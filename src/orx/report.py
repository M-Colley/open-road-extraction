"""`orx report --matrix <name>`: collect run outputs into `results/` and analyze a matrix.

`collect` copies the config, run metadata, training log, and evaluation outputs of every run to
`results/runs/<run name>/seed<k>/`. `analyze` reads only `results/`, so the tables can be
recomputed without the run directories. It writes `results/<matrix>/runs.csv` (every evaluation
of every run), `results/<matrix>/summary.csv` (metrics per group and target, mean and SD over
runs), and `results/<matrix>/tests.csv` (paired tests).

Paired tests follow plan Section 8. Each tile's IoU is averaged over the runs of a group that
evaluated the target. The Wilcoxon signed-rank test runs across tiles, and Holm correction runs
over all tests of the matrix. The 95% CI of the mean tile IoU difference resamples whole blocks:
zoom 15 blocks for SpaceNet chips and single tiles elsewhere.
"""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf

from orx.ablate import load_matrix, runs
from orx.config import load_config
from orx.metrics import summarize
from orx.paths import results_dir, runs_dir
from orx.stats import block_ci, holm, paired_test, run_test

log = logging.getLogger(__name__)
COPY = ("config.yaml", "run.json", "done.json")


def run_name(exp: str) -> str:
    return load_config(exp).name


def results_run_dir(name: str, seed: int) -> Path:
    return results_dir() / "runs" / name / f"seed{seed}"


def collect(m: DictConfig) -> int:
    """Copy outputs of finished runs into `results/runs`. Returns the number of runs copied.

    The E-A6 outputs (`missing_*`), the width measurements (`width_*`), and the tuned thresholds
    (`threshold_*`) are copied, but not the graphs and candidates, which derive from SpaceNet
    imagery and OSM. The M7 grid searches of an experiment (`m7_*`, or `m7w_*` for the tag `m7w`)
    go to `results/runs/<name>/`. For a run with M5 targets, the settings and the tau_high table
    of its label set (from the run's saved `config.yaml`) go to the run as `pseudo.json`.
    """
    n = 0
    for exp, seed in runs(m):
        name = run_name(exp)
        src = runs_dir() / name / f"seed{seed}"
        if not (src / "done.json").is_file():
            continue
        dst = results_run_dir(name, seed)
        dst.mkdir(parents=True, exist_ok=True)
        files = [*(src / c for c in COPY), *sorted(src.glob("eval_*"))]
        files += sorted(src.glob("missing_*")) + sorted(src.glob("lanes_*"))
        files += sorted(src.glob("width_*")) + sorted(src.glob("threshold_*"))
        saved = OmegaConf.load(src / "config.yaml") if (src / "config.yaml").is_file() else None
        if isinstance(saved, DictConfig) and saved.get("pseudo"):
            from orx.config import data_root

            files.append(data_root(saved) / "labels" / saved.data.label_train / "pseudo.json")
        for f in files:
            if f.is_file():
                shutil.copy2(f, dst / f.name)
        for f in sorted((runs_dir() / name).glob("m7*_*")):
            shutil.copy2(f, dst.parent / f.name)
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


def with_metrics(e: dict, tiles: pd.DataFrame, keys) -> dict:
    """The evaluation summary `e`. Metrics in `keys` that `e` lacks, because they were added after
    the evaluation ran, are computed from the tile counts."""
    if all(k in e for k in keys):
        return e
    return summarize(tiles) | e


def summary(m: DictConfig) -> pd.DataFrame:
    r = m.report
    rows = []
    for group, exps in r.groups.items():
        names = [run_name(e) for e in exps]
        for target in r.targets:
            evals = _evals(names, m.seeds, target, r.ckpt)
            if not evals:
                continue
            s = pd.DataFrame([with_metrics(e, df, r.metrics) for e, df in evals])
            row = {"group": group, "target": target, "n_runs": len(s), "n_tiles": s.n_tiles.max()}
            for k in r.metrics:
                row[f"{k}_mean"] = s[k].mean()
                row[f"{k}_sd"] = s[k].std(ddof=1) if len(s) > 1 else np.nan
            ref = r.get("reference", {}).get("iou", {}).get(group, {})
            row["reference_iou"] = ref.get(target, np.nan)
            rows.append(row)
    return pd.DataFrame(rows)


def run_tile_ious(names: list[str], seeds, target: str, ckpt: str) -> list[pd.Series]:
    """Tile IoU of each run that evaluated `target`, indexed by tile id."""
    return [df.set_index("id").pipe(tile_iou) for _, df in _evals(names, seeds, target, ckpt)]


def per_tile(names: list[str], seeds, target: str, ckpt: str) -> pd.Series:
    """Tile IoU averaged over all runs that evaluated `target`, indexed by tile id."""
    runs_ = run_tile_ious(names, seeds, target, ckpt)
    if not runs_:
        return pd.Series(dtype=float)
    return pd.concat(runs_, axis=1).mean(axis=1, skipna=True)


def seed_tests(m: DictConfig) -> pd.DataFrame:
    """Run-level re-analysis of the H1 tests (post hoc, docs/preregistration.md).

    Each test keeps the tiles of its chip-level test. The value of a run is its mean tile IoU over
    these tiles, where defined, and Welch's t-test compares the runs of the two groups
    (`orx.stats.run_test`), with Holm correction over the tests.
    """
    r = m.report
    rows = []
    for t in r.tests:
        a_names = [run_name(e) for e in r.groups[t.a]]
        b_names = [run_name(e) for e in r.groups[t.b]]
        for target in t.targets:
            ra = run_tile_ious(a_names, m.seeds, target, r.ckpt)
            rb = run_tile_ious(b_names, m.seeds, target, r.ckpt)
            if not ra or not rb:
                continue
            a = pd.concat(ra, axis=1).mean(axis=1, skipna=True)
            b = pd.concat(rb, axis=1).mean(axis=1, skipna=True)
            ids = a.index.intersection(b.index)
            ok = ids[np.isfinite((a[ids] - b[ids]).to_numpy())]
            res = run_test([s.reindex(ok).mean() for s in ra], [s.reindex(ok).mean() for s in rb])
            rows.append({"a": t.a, "b": t.b, "target": target, "n_tiles": len(ok), **res})
    df = pd.DataFrame(rows)
    if not df.empty:
        df["p_holm"] = holm(df["p"].to_numpy())
        df["supported"] = (df["p_holm"] < r.alpha) & (df["mean_diff"] > 0)
    return df


def tests(m: DictConfig) -> pd.DataFrame:
    r = m.report
    blocks = chip_blocks()
    rows = []
    for t in r.tests:
        a_names = [run_name(e) for e in r.groups[t.a]]
        b_names = [run_name(e) for e in r.groups[t.b]]
        for target in t.targets:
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


TITLES = {
    "vegas": "Vegas",
    "paris": "Paris",
    "shanghai": "Shanghai",
    "khartoum": "Khartoum",
    "vegas_w12": "Vegas",
    "paris_w12": "Paris",
    "shanghai_w12": "Shanghai",
    "khartoum_w12": "Khartoum",
    "moscow": "Moscow",
    "mumbai": "Mumbai",
    "massachusetts": "Massachusetts",
    "deepglobe": "DeepGlobe",
    "osm": "OSM",
    "bce": "BCE only",
    "dice": "BCE + Dice",
    "control": "Control labels",
    "training": "Training labels",
    "tile_iou_mean": "Mean tile IoU",
    "precision": "Pixel precision",
    "recall": "Pixel recall",
    "completeness": "Completeness",
    "correctness": "Correctness",
    "quality": "Quality",
    "cldice": "clDice",
    "pred_width_px": "Predicted width (px)",
    "label_width_px": "Label width (px)",
}


def _title(key: str) -> str:
    return TITLES.get(key, key)


def _mean_sd(mean: float, sd: float) -> str:
    if pd.isna(mean):
        return ""
    return f"{mean:.3f}" if pd.isna(sd) else f"{mean:.3f} ± {sd:.3f}"


def _num(v: float, digits: int = 3) -> str:
    return "" if pd.isna(v) else f"{v:.{digits}f}"


def _p(p: float) -> str:
    if pd.isna(p):
        return ""
    return "< .001" if p < 0.001 else f"{p:.3f}".replace("0.", ".", 1)


def tables(
    m: DictConfig, s: pd.DataFrame, t: pd.DataFrame, st: pd.DataFrame | None = None
) -> dict[str, str]:
    """Markdown bodies of the marked report tables, keyed by `<matrix>: <table>`. `st` holds the
    seed-level tests (`seed_tests`)."""
    from orx.data.card import md

    r, out = m.report, {}
    if st is not None and not st.empty:
        chip = {} if t.empty else {(x.target, x.a, x.b): x.supported for x in t.itertuples()}
        rows = [
            {
                "Comparison": f"{_title(x.a)} vs {_title(x.b)}",
                "Target": _title(x.target),
                "Runs": f"{x.n_runs_a} vs {x.n_runs_b}",
                "SD of runs": f"{_num(x.sd_a)} vs {_num(x.sd_b)}",
                "Mean difference [95% CI]": f"{_num(x.mean_diff)} "
                f"[{_num(x.ci_low)}, {_num(x.ci_high)}]",
                "t": _num(x.t, 2),
                "df": _num(x.df, 1),
                "p (Holm)": _p(x.p_holm),
                "Supported": "yes" if x.supported else "no",
                "Supported at chip level": {True: "yes", False: "no"}.get(
                    chip.get((x.target, x.a, x.b)), ""
                ),
            }
            for x in st.itertuples()
        ]
        out[f"{m.name}: seed-level tests"] = md(pd.DataFrame(rows))
    refs = r.get("reference", {}).get("iou", {})
    groups = list(r.groups)
    if not s.empty:
        rows = []
        for target in r.targets:
            row, ours, paper = {"Target": _title(target)}, {}, {}
            for g in groups:
                hit = s[(s.group == g) & (s.target == target)]
                paper[g] = refs.get(g, {}).get(target)
                ours[g] = np.nan if hit.empty else hit.iou_mean.iloc[0]
                row[f"{_title(g)} paper"] = "" if paper[g] is None else f"{paper[g]:.3f}"
                row[f"{_title(g)} ours"] = (
                    "" if hit.empty else _mean_sd(ours[g], hit.iou_sd.iloc[0])
                )
                row[f"{_title(g)} runs"] = "" if hit.empty else str(int(hit.n_runs.iloc[0]))
            if len(groups) == 2:
                a, b = groups
                known = None not in (paper[a], paper[b]) and not pd.isna(ours[a] - ours[b])
                same = np.sign(ours[a] - ours[b]) == np.sign(paper[a] - paper[b]) if known else None
                row["Same order as paper"] = "" if same is None else ("yes" if same else "no")
            rows.append(row)
        out[f"{m.name}: pooled IoU"] = md(pd.DataFrame(rows))
        metrics = [k for k in r.metrics if k != "iou"]
        sec = s.assign(
            Group=s.group.map(_title),
            Target=s.target.map(_title),
            **{
                k: [_mean_sd(a, b) for a, b in zip(s[f"{k}_mean"], s[f"{k}_sd"], strict=True)]
                for k in metrics
            },
        )
        sec = sec[["Group", "Target", *metrics]].rename(columns={k: _title(k) for k in metrics})
        out[f"{m.name}: secondary metrics"] = md(sec)
    if not t.empty:
        rows = [
            {
                "Comparison": f"{_title(x.a)} vs {_title(x.b)}",
                "Target": _title(x.target),
                "Pairs": int(x.n_pairs),
                "Blocks": int(x.n_blocks),
                "Mean difference [95% CI]": f"{_num(x.mean_diff)} "
                f"[{_num(x.ci_low)}, {_num(x.ci_high)}]",
                "Median difference": _num(x.median_diff),
                "W": _num(x.w, 0),
                "p (Holm)": _p(x.p_holm),
                "r": _num(x.r_rb, 2),
                "Supported": "yes" if x.supported else "no",
            }
            for x in t.itertuples()
        ]
        out[f"{m.name}: paired tests"] = md(pd.DataFrame(rows))
    return out


def compute_table(path: Path) -> str | None:
    """GPU and CPU hours per experiment from `compute.csv`; `None` if the file is missing."""
    from orx.data.card import md

    if not path.is_file():
        return None
    df = pd.read_csv(path)
    hours = df.pivot_table(index="experiment", columns="device", values="wall_s", aggfunc="sum")
    hours = hours.reindex(columns=["gpu", "cpu"]).fillna(0) / 3600
    hours = hours.reindex(df["experiment"].unique())
    out = pd.DataFrame(
        {
            "Experiment": hours.index,
            "Stages": df.groupby("experiment", sort=False).size().to_numpy(),
            "GPU-hours": hours["gpu"].to_numpy(),
            "CPU hours": hours["cpu"].to_numpy(),
        }
    )
    out.loc[len(out)] = [
        "Total",
        out["Stages"].sum(),
        out["GPU-hours"].sum(),
        out["CPU hours"].sum(),
    ]
    for c in ("GPU-hours", "CPU hours"):
        out[c] = out[c].map("{:.2f}".format)
    return md(out)


def fill_report(
    m: DictConfig,
    s: pd.DataFrame,
    t: pd.DataFrame,
    doc: Path | None = None,
    st: pd.DataFrame | None = None,
) -> None:
    """Rewrite the marked tables of `docs/report.md` that belong to this matrix."""
    from orx.data.card import fill
    from orx.paths import repo_root

    doc = doc or repo_root() / "docs" / "report.md"
    if doc.is_file():
        text = doc.read_text(encoding="utf-8")
        doc.write_text(fill(text, tables(m, s, t, st)), encoding="utf-8", newline="\n")


def run(name: str | Path, copy: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Collect and analyze a matrix. Phase 3 and Track B matrices (`report.kind: phase3`,
    `track_b`, or `t1`) use `orx.analysis`, E-A6 (`report.kind: missing`) uses
    `orx.conflate`, E-B6 (`report.kind: lanes`) uses `orx.lanes`, and the analyses of the width
    (`report.kind: width`) and of the label offsets (`report.kind: offsets`) use `orx.width` and
    `orx.offsets`. `report.kind: thresholds` joins the tests of other matrices (`orx.thresholds`),
    and `report.kind: factorial` tests the effects of E-A10 (`orx.factorial`).
    A matrix with a `zeroshot` section (E-B5) also fills the table of `orx.zeroshot`."""
    m = load_matrix(name)
    if copy:
        log.info("collected %d runs into %s", collect(m), results_dir() / "runs")
    if m.report.get("kind") in ("phase3", "track_b", "t1"):
        from orx import analysis

        out = analysis.run(m)
        if m.get("zeroshot"):
            from orx import zeroshot

            zeroshot.report(m)
        return out
    if m.report.get("kind") == "missing":
        from orx import conflate

        return conflate.report(m)
    if m.report.get("kind") == "width":
        from orx import width

        return width.report(m)
    if m.report.get("kind") == "offsets":
        from orx import offsets

        return offsets.report(m)
    if m.report.get("kind") == "thresholds":
        from orx import thresholds

        return thresholds.report(m)
    if m.report.get("kind") == "factorial":
        from orx import factorial

        return factorial.report(m)
    if m.report.get("kind") == "lanes":
        from orx import lanes

        return lanes.report(m)
    s, t = analyze(m)
    st = seed_tests(m)
    st.to_csv(
        results_dir() / m.name / "seed_tests.csv",
        index=False,
        lineterminator="\n",
        float_format="%.6g",
    )
    fill_report(m, s, t, st=st)
    return s, t
