"""The repeated tests at the threshold 0.5 and at the tuned thresholds (exploratory).

`orx report --matrix tuned` (`report.kind: thresholds`) reads finished results and runs no test.
Each entry of `report.pairs` names a matrix and its repetition at the tuned thresholds. Their tests
are joined at the chip level (`tests.csv` or `comparisons.csv`) and at the run level
(`seed_tests.csv` or `seed_comparisons.csv`). A test has the outcome `higher` or `lower` when its
Holm-adjusted p is below `report.alpha`, by the sign of its effect size, and `none` otherwise. A
non-inferiority check `passes` or `fails`. The table `<matrix>: tests` of `docs/report.md` shows
the differences and marks the changed outcomes. The table `<matrix>: thresholds` shows the tuned
thresholds of the runs of each arm in `report.arms` and their validation IoU at 0.5 and at the
tuned threshold (`threshold_val_<ckpt>.json`). It also shows half of the F1 score at the tuned
threshold, IoU / (1 + IoU). This value is the best threshold of calibrated probabilities (Lipton
et al., 2014, https://doi.org/10.1007/978-3-662-44851-9_15).
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from omegaconf import DictConfig

KEYS = ["comparison", "metric", "test"]


def outcome(t: pd.DataFrame, alpha: float) -> pd.Series:
    """The outcome of each test, see the module docstring."""
    effect = t["r_rb"] if "r_rb" in t else t["mean_diff"]
    significant = np.where(effect > 0, "higher", "lower")
    out = pd.Series(np.where(t["p_holm"] < alpha, significant, "none"), t.index)
    check = t["test"] == "noninferiority"
    out[check] = np.where(t.loc[check, "noninferior"].astype(float) == 1, "passes", "fails")
    return out


def load_tests(name: str, level: str, alpha: float) -> pd.DataFrame:
    """The Holm family and the non-inferiority checks of one matrix at the level `chips` or
    `runs`: the keys, the difference with its 95% CI, and the outcome. The tests of E-A1 compare
    the tile IoU on several targets, so the target enters the metric."""
    from orx.analysis import TITLES as METRICS
    from orx.paths import results_dir
    from orx.report import TITLES

    prefix, folder = {"chips": "", "runs": "seed_"}[level], results_dir() / name
    path = folder / f"{prefix}comparisons.csv"
    if path.is_file():
        t = pd.read_csv(path)
        t = t[t["kind"] == "test"].reset_index(drop=True)
        t["metric"] = t["metric"].map(lambda x: METRICS.get(x, x))
    else:
        t = pd.read_csv(folder / f"{prefix}tests.csv")
        t = t.assign(test="superiority", noninferior=np.nan)
        t["metric"] = "IoU, " + t["target"].map(lambda x: TITLES.get(x, x))
    a, b = (t[c].map(lambda x: TITLES.get(x, x)) for c in ("a", "b"))
    t = t.assign(comparison=a + " vs " + b, outcome=outcome(t, alpha))
    return t[[*KEYS, "mean_diff", "ci_low", "ci_high", "p_holm", "outcome"]]


def join(m: DictConfig) -> pd.DataFrame:
    """One row per test and level with the columns of `load_tests` at 0.5 (`_default`) and at the
    tuned thresholds (`_tuned`), and whether the outcome changed."""
    frames = []
    for experiment, (default, tuned) in m.report.pairs.items():
        for level in ("chips", "runs"):
            a, b = (load_tests(n, level, float(m.report.alpha)) for n in (default, tuned))
            t = a.merge(b, on=KEYS, how="outer", suffixes=("_default", "_tuned"), indicator=True)
            if (t.pop("_merge") != "both").any():
                raise ValueError(f"{default} and {tuned} hold different tests at the level {level}")
            t = a[KEYS].merge(t, on=KEYS)  # the order of the original table
            frames.append(t.assign(experiment=experiment, level=level))
    out = pd.concat(frames, ignore_index=True)
    out["changed"] = out["outcome_default"] != out["outcome_tuned"]
    return out[["experiment", "level", *(c for c in out if c not in ("experiment", "level"))]]


def load_thresholds(m: DictConfig) -> pd.DataFrame:
    """One row per run of `report.arms`: the tuned threshold, the validation IoU at 0.5 and at the
    tuned threshold, and half of the F1 score there. An arm lists its `runs` (experiments) and may
    set `seeds` and `ckpt`."""
    from orx.report import results_run_dir, run_name

    rows = []
    for arm, spec in m.report.arms.items():
        for name in (run_name(e) for e in spec.runs):
            for seed in (int(s) for s in spec.get("seeds") or m.seeds):
                path = (
                    results_run_dir(name, seed) / f"threshold_val_{spec.get('ckpt', 'best')}.json"
                )
                got = json.loads(path.read_text())
                row = {k: got[k] for k in ("threshold", "iou_at_default", "iou")}
                row["half_f1"] = got["iou"] / (1 + got["iou"])
                rows.append({"arm": arm, "run": name, "seed": seed, **row})
    return pd.DataFrame(rows)


def tests_table(t: pd.DataFrame) -> str:
    """Markdown body: one row per test, the differences with their CIs at both thresholds and both
    levels, an asterisk for a significant difference, and the levels with a changed outcome."""

    def cell(r, which: str) -> str:
        mean, low, high = (r[f"{c}_{which}"] for c in ("mean_diff", "ci_low", "ci_high"))
        star = "\\*" if r[f"outcome_{which}"] in ("higher", "lower") else ""
        return f"{mean:.3f} [{low:.3f}, {high:.3f}]{star}"

    head = ["Experiment", "Comparison", "Metric", "Chips, 0.5", "Chips, tuned", "Runs, 0.5"]
    head += ["Runs, tuned", "Changed"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for (experiment, comparison, metric, test), g in t.groupby(["experiment", *KEYS], sort=False):
        levels = g.set_index("level")
        note = " (non-inferiority)" if test == "noninferiority" else ""
        cells = [experiment, comparison, metric + note]
        for level in ("chips", "runs"):
            cells += [cell(levels.loc[level], w) for w in ("default", "tuned")]
        cells.append(" and ".join(x for x in levels.index if levels.loc[x, "changed"]) or "no")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def thresholds_table(t: pd.DataFrame) -> str:
    """Markdown body: one row per arm, mean ± SD over its runs, and the range of the thresholds."""
    from orx.width import _cell

    head = ["Arm", "Runs", "Tuned threshold", "Range", "Half of F1", "Validation IoU at 0.5"]
    head.append("Validation IoU at the tuned threshold")
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for arm, g in t.groupby("arm", sort=False):
        v = g["threshold"]
        cells = [arm, str(len(g)), _cell(v, 2), f"{v.min():.2f} to {v.max():.2f}"]
        cells.append(_cell(g["half_f1"], 2))
        cells += [_cell(g[c], 3) for c in ("iou_at_default", "iou")]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def report(m: DictConfig, doc=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Write `results/<name>/tests.csv` and `thresholds.csv`, and fill the tables `<name>: tests`
    and `<name>: thresholds` of the report. Returns both frames."""
    from orx.data.card import fill
    from orx.paths import repo_root, results_dir

    tests, runs = join(m), load_thresholds(m)
    out = results_dir() / m.name
    out.mkdir(parents=True, exist_ok=True)
    for name, frame in (("tests", tests), ("thresholds", runs)):
        frame.to_csv(out / f"{name}.csv", index=False, lineterminator="\n", float_format="%.6g")
    doc = doc or repo_root() / "docs" / "report.md"
    if doc.is_file():
        body = {f"{m.name}: tests": tests_table(tests)}
        body[f"{m.name}: thresholds"] = thresholds_table(runs)
        doc.write_text(fill(doc.read_text("utf-8"), body), "utf-8", newline="\n")
    return tests, runs
