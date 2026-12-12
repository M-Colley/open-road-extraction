"""Phase 3 and Track B analysis (docs/preregistration.md): chip metrics per arm, paired
comparisons, hypothesis decisions, and selections.

`report.kind` selects the profile: `phase3` scores SpaceNet chips with `orx.metrics.tile_scores`
and resamples zoom 15 blocks; `track_b` scores Dutch blocks with `orx.layer_metrics.layer_scores`
and resamples 3 x 3 block groups; `t1` scores the tiles of the gold set T1 as `track_b` does
and resamples single tiles, which do not overlap. The `report` section of a matrix holds:

- `arms`: label to experiment. An arm uses the matrix seeds, or the `seeds` of a comparison.
- `targets`: the evaluation targets of the arm summary, `target`: the target of the
  comparisons, `select_on`: the target of the selections, and `ckpt`.
- `tests`: the Holm family of superiority tests. An entry has `a`, `b`, `metrics`, and
  optionally `hypothesis`, `seeds`, `a_tag`, `b_tag`, `noninferior` ({metric: margin}), and
  `superior_by` ({metric: margin}). `metrics` may be empty.
- `exploratory`: comparisons with unadjusted p-values, in the same format.
- `differences`: descriptive comparisons, in the same format. The tables show their CIs only.
- `select`: {name: {candidates: [labels], baseline: label, metric, seeds}}. The candidate with
  the highest mean over its runs is chosen, and each candidate is compared with the baseline.

Each chip's metric is averaged over the runs of an arm where it is defined. A comparison drops
the chips that are undefined in every run of either arm and reports their number. The Wilcoxon
signed-rank test runs over the paired chip values, and the effect size is the matched-pairs
rank-biserial correlation r. A test favors arm a when its p-value is below alpha and r is
positive. The 95% CI of the mean chip difference is a BCa bootstrap over the block means. A
non-inferiority check passes when the lower CI bound lies above minus the margin, and a margin
check (`superior_by`) passes when the lower CI bound lies above the margin.

The post hoc seed-level re-analysis (`seed_comparisons`) repeats the comparisons of `tests` and
`exploratory` with the training runs as the unit: Welch's t-test over the run means of the chips
of each chip-level test, or the paired t-test for two tags of the same runs.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from omegaconf import DictConfig

from orx import report
from orx.layer_metrics import layer_scores
from orx.metrics import tile_scores
from orx.report import chip_blocks, results_run_dir, run_name
from orx.stats import block_ci, holm, paired_test, run_test

log = logging.getLogger(__name__)
CHIP_METRICS = ("iou", "completeness", "correctness", "relaxed_f1", "cldice", "apls")
POOLED_METRICS = (
    "iou",
    "completeness",
    "correctness",
    "relaxed_f1",
    "quality",
    "cldice",
    "apls_tile_mean",
    "pred_width_px",
)
KINDS = {"tests": "test", "exploratory": "exploratory", "differences": "difference"}
LAYER_CHIP_METRICS = (
    "miou",
    "iou_surface",
    "iou_line",
    "iou_crossing",
    "iou_stop",
    "iou_arrow",
    "line_f1_1px",
    "line_f1_3px",
    "inst_f1_crossing",
    "inst_f1_stop",
    "inst_f1_arrow",
)
MARKINGS = ("line", "crossing", "stop", "arrow")


def track_b_blocks() -> pd.Series:
    """3 x 3 block group of every Track B block id, as in the validation split."""
    from orx.data.nl import all_blocks, load_cfg
    from orx.data.nl_labels import block_groups

    cfg = load_cfg()
    b = all_blocks(cfg)
    keys = block_groups(b, int(cfg.split.group_blocks))
    return pd.Series(keys.to_numpy(), index=(b.region + "/" + b.block).to_numpy())


@dataclass(frozen=True)
class Profile:
    """Scorer, resampling blocks, and metric lists of a kind of matrix."""

    scorer: Callable[[pd.DataFrame], pd.DataFrame]
    blocks: Callable[[], pd.Series]
    chip: tuple[str, ...]  # chip metrics of the comparisons and the arm summary
    pooled: tuple[str, ...]  # keys of the evaluation summaries
    table: tuple[str, ...]  # chip metrics of the report table
    aoi: tuple[str, ...]  # metrics per AOI; empty skips the AOI table
    phase: str  # results/<phase>/compute.csv


PROFILES = {
    "phase3": Profile(
        tile_scores,
        chip_blocks,
        CHIP_METRICS,
        POOLED_METRICS,
        ("iou", "relaxed_f1", "cldice", "apls"),
        ("iou", "relaxed_f1", "apls"),
        "phase3",
    ),
    "track_b": Profile(
        layer_scores,
        track_b_blocks,
        LAYER_CHIP_METRICS,
        (*LAYER_CHIP_METRICS, "miou_tile_mean"),
        ("miou", "iou_surface", "line_f1_3px", "inst_f1_crossing", "inst_f1_stop", "inst_f1_arrow"),
        (),
        "phase5",
    ),
}


def tile_groups() -> pd.Series:
    """No group map: every tile is its own bootstrap group."""
    return pd.Series(dtype=object)


PROFILES["t1"] = replace(PROFILES["track_b"], blocks=tile_groups)
LAYER_KINDS = ("track_b", "t1")


def profile(m: DictConfig) -> Profile:
    return PROFILES[m.report.get("kind", "phase3")]


def _stem(target: str, ckpt: str, tag: str | None = None) -> str:
    return f"{target}_{ckpt}_{tag}" if tag else f"{target}_{ckpt}"


def run_tiles(
    name: str, seed: int, target: str, ckpt: str = "best", tag: str | None = None
) -> pd.DataFrame | None:
    """Chip counts of one run in `results/runs`, indexed by chip id. None without outputs."""
    csv = results_run_dir(name, seed) / f"eval_{_stem(target, ckpt, tag)}_tiles.csv"
    if not csv.is_file():
        return None
    return pd.read_csv(csv, dtype={"id": str}).set_index("id")


def run_chips(
    name: str,
    seed: int,
    target: str,
    ckpt: str = "best",
    tag: str | None = None,
    scorer: Callable[[pd.DataFrame], pd.DataFrame] = tile_scores,
) -> pd.DataFrame | None:
    """Chip metrics of one run in `results/runs`, indexed by chip id. None without outputs."""
    df = run_tiles(name, seed, target, ckpt, tag)
    return None if df is None else scorer(df.reset_index()).set_index("id")


def run_summaries(
    name: str, seeds, target: str, ckpt: str = "best", tag: str | None = None
) -> pd.DataFrame:
    """The evaluation summaries of the runs of `name` with outputs for `target`."""
    rows = []
    for seed in seeds:
        js = results_run_dir(name, int(seed)) / f"eval_{_stem(target, ckpt, tag)}.json"
        if js.is_file():
            rows.append(json.loads(js.read_text()))
    return pd.DataFrame(rows)


def arm_runs(
    name: str,
    seeds,
    target: str,
    ckpt: str = "best",
    tag: str | None = None,
    p: Profile | None = None,
) -> dict[int, pd.DataFrame]:
    """Chip metrics of each run of `name` with outputs for `target`, keyed by seed."""
    p = p or PROFILES["phase3"]
    out = {}
    for s in seeds:
        f = run_chips(name, int(s), target, ckpt, tag, p.scorer)
        if f is not None:
            out[int(s)] = f
    return out


def _average(runs: dict[int, pd.DataFrame], p: Profile) -> tuple[pd.DataFrame, int]:
    if not runs:
        return pd.DataFrame(columns=list(p.chip)), 0
    return pd.concat(list(runs.values())).groupby(level=0).mean(), len(runs)


def arm_chips(
    name: str,
    seeds,
    target: str,
    ckpt: str = "best",
    tag: str | None = None,
    p: Profile | None = None,
) -> tuple[pd.DataFrame, int]:
    """Chip metrics averaged over the runs where each is defined, and the number of runs."""
    p = p or PROFILES["phase3"]
    return _average(arm_runs(name, seeds, target, ckpt, tag, p), p)


def _blocks_of(ids: pd.Index, blocks: pd.Series) -> np.ndarray:
    """The block of each chip id. A chip without a known block is its own block."""
    keys = pd.Series(ids, index=ids, dtype=object)
    mapped = keys.map(blocks).astype(object)
    return mapped.where(mapped.notna(), keys).to_numpy(dtype=object)


def compare(
    a: pd.Series, b: pd.Series, blocks: pd.Series, seed: int = 0, n_resamples: int = 10_000
) -> dict:
    """Paired comparison of the chip values a minus b over the chips defined in both."""
    ids = a.index.union(b.index)
    a, b = a.reindex(ids), b.reindex(ids)
    ok = (a.notna() & b.notna()).to_numpy()
    d = (a - b)[ok]
    blk = _blocks_of(d.index, blocks)
    low, high = block_ci(d.to_numpy(), blk, n_resamples=n_resamples, seed=seed)
    return {
        "n_chips": len(ids),
        "n_dropped": int((~ok).sum()),
        "n_blocks": len(set(blk)),
        **paired_test(a[ok].to_numpy(), b[ok].to_numpy()),
        "ci_low": low,
        "ci_high": high,
    }


def block_mean_ci(
    values: pd.Series, blocks: pd.Series, seed: int = 0, n_resamples: int = 10_000
) -> tuple[float, float, float]:
    """Mean of the defined chip values and its block bootstrap 95% CI."""
    v = values.dropna()
    if v.empty:
        return float("nan"), float("nan"), float("nan")
    low, high = block_ci(v.to_numpy(), _blocks_of(v.index, blocks), n_resamples, seed=seed)
    return float(v.mean()), low, high


class Arms:
    """Run and chip tables of the arms of a matrix, cached by arm, seeds, target, and tag."""

    def __init__(self, m: DictConfig):
        self.m, self.r, self.p = m, m.report, profile(m)
        self._runs: dict = {}
        self._chips: dict = {}

    def name(self, label: str) -> str:
        return run_name(self.r.arms[label])

    def _key(self, label: str, seeds, target: str | None, tag: str | None) -> tuple:
        seeds = tuple(int(s) for s in (self.m.seeds if seeds is None else seeds))
        return (label, seeds, target or self.r.target, tag)

    def runs(
        self, label: str, seeds=None, target: str | None = None, tag: str | None = None
    ) -> dict[int, pd.DataFrame]:
        key = self._key(label, seeds, target, tag)
        if key not in self._runs:
            _, s, t, g = key
            self._runs[key] = arm_runs(self.name(label), s, t, self.r.ckpt, g, self.p)
        return self._runs[key]

    def chips(
        self, label: str, seeds=None, target: str | None = None, tag: str | None = None
    ) -> tuple[pd.DataFrame, int]:
        key = self._key(label, seeds, target, tag)
        if key not in self._chips:
            self._chips[key] = _average(self.runs(label, seeds, target, tag), self.p)
        return self._chips[key]


def _label(arm: str, tag: str | None) -> str:
    return f"{arm} ({tag})" if tag else arm


def comparisons(m: DictConfig, arms: Arms | None = None) -> pd.DataFrame:
    """Every comparison of `tests`, `exploratory`, and `differences`, one row per metric.

    A comparison enters only when both arms have runs. `p_holm` adjusts the superiority tests of
    `tests` as one family.
    """
    r = m.report
    arms = arms or Arms(m)
    blocks = arms.p.blocks()
    seed, n_res = int(r.get("seed", 0)), int(r.get("n_resamples", 10_000))
    alpha = float(r.get("alpha", 0.05))
    rows = []
    for section, kind in KINDS.items():
        for spec in r.get(section) or []:
            seeds = spec.get("seeds")
            a_tag, b_tag = spec.get("a_tag"), spec.get("b_tag")
            ca, na = arms.chips(spec.a, seeds, tag=a_tag)
            cb, nb = arms.chips(spec.b, seeds, tag=b_tag)
            if na == 0 or nb == 0:
                continue
            base = {
                "kind": kind,
                "hypothesis": spec.get("hypothesis", ""),
                "a": _label(spec.a, a_tag),
                "b": _label(spec.b, b_tag),
                "runs_a": na,
                "runs_b": nb,
            }
            for metric, test, margin in _checks(spec):
                res = compare(ca[metric], cb[metric], blocks, seed, n_res)
                rows.append(base | {"metric": metric, "test": test, "margin": margin} | res)
    df = pd.DataFrame(rows)
    return df if df.empty else _flags(df, alpha, "r_rb")


def _checks(spec) -> list[tuple[str, str, float]]:
    """(metric, test, margin) of the superiority tests and the checks of a comparison."""
    checks = [(metric, "superiority", np.nan) for metric in spec.metrics]
    checks += [(k, "noninferiority", float(v)) for k, v in (spec.get("noninferior") or {}).items()]
    checks += [(k, "margin", float(v)) for k, v in (spec.get("superior_by") or {}).items()]
    return checks


def _flags(df: pd.DataFrame, alpha: float, sign: str) -> pd.DataFrame:
    """Holm over the superiority tests of `tests`, direction flags by the sign of column `sign`,
    and the non-inferiority and margin checks on the lower CI bound."""
    family = ((df.kind == "test") & (df.test == "superiority")).to_numpy()
    df["p_holm"] = np.nan
    df.loc[family, "p_holm"] = holm(df.loc[family, "p"].to_numpy(), alpha)
    p = df.p_holm.where(df.kind == "test", df.p).where(df.test == "superiority")
    df["favors_a"] = (p < alpha) & (df[sign] > 0)
    df["favors_b"] = (p < alpha) & (df[sign] < 0)
    df["noninferior"] = np.where(df.test == "noninferiority", df.ci_low > -df.margin, np.nan)
    df["exceeds"] = np.where(df.test == "margin", df.ci_low > df.margin, np.nan)
    return df


def seed_comparisons(m: DictConfig, arms: Arms | None = None) -> pd.DataFrame:
    """Run-level re-analysis of the comparisons of `tests` and `exploratory` (post hoc).

    Each comparison keeps the chips of its chip-level test, where the run-averaged values of both
    arms are defined. The value of a run is the mean of its chip values over these chips, where
    defined. Welch's t-test compares the runs of two experiments, and the paired t-test the runs
    of one experiment under two tags (`orx.stats.run_test`). The Holm family, the flags, and the
    checks follow `comparisons`, with the sign of the mean difference in place of r.
    """
    r = m.report
    arms = arms or Arms(m)
    alpha = float(r.get("alpha", 0.05))
    rows = []
    for section in ("tests", "exploratory"):
        for spec in r.get(section) or []:
            seeds = spec.get("seeds")
            a_tag, b_tag = spec.get("a_tag"), spec.get("b_tag")
            ca, na = arms.chips(spec.a, seeds, tag=a_tag)
            cb, nb = arms.chips(spec.b, seeds, tag=b_tag)
            if na == 0 or nb == 0:
                continue
            ra, rb = arms.runs(spec.a, seeds, tag=a_tag), arms.runs(spec.b, seeds, tag=b_tag)
            paired = arms.name(spec.a) == arms.name(spec.b)
            if paired:
                common = [s for s in ra if s in rb]
                ra, rb = {s: ra[s] for s in common}, {s: rb[s] for s in common}
            base = {
                "kind": KINDS[section],
                "hypothesis": spec.get("hypothesis", ""),
                "a": _label(spec.a, a_tag),
                "b": _label(spec.b, b_tag),
                "paired": paired,
            }
            ids = ca.index.union(cb.index)
            for metric, test, margin in _checks(spec):
                ok = ids[(ca[metric].reindex(ids).notna() & cb[metric].reindex(ids).notna()).values]
                va = [f[metric].reindex(ok).mean() for f in ra.values()]
                vb = [f[metric].reindex(ok).mean() for f in rb.values()]
                res = run_test(va, vb, paired=paired)
                row = {"metric": metric, "test": test, "margin": margin, "n_chips": len(ok)}
                rows.append(base | row | res)
    df = pd.DataFrame(rows)
    return df if df.empty else _flags(df, alpha, "mean_diff")


def decide(t: pd.DataFrame) -> pd.DataFrame:
    """Status of each hypothesis from its confirmatory comparisons (preregistration item 7).

    A comparison holds when every superiority metric favors arm a and every non-inferiority
    and margin check passes. A hypothesis is supported when every comparison holds, partially
    supported when at least one holds, and not supported otherwise. A metric that favors arm b
    contradicts the hypothesis on that comparison. A hypothesis with exploratory comparisons
    only has no confirmatory test.
    """
    rows = []
    if t.empty:
        return pd.DataFrame(rows)
    named = t[t.hypothesis != ""]
    for h, g in named.groupby("hypothesis", sort=False):
        conf = g[g.kind == "test"]
        if conf.empty:
            rows.append(
                {
                    "hypothesis": h,
                    "comparisons": 0,
                    "holding": 0,
                    "status": "no confirmatory test",
                    "contradicted": "",
                }
            )
            continue
        holds, against = [], []
        for (a, b), c in conf.groupby(["a", "b"], sort=False):
            sup, ni = c[c.test == "superiority"], c[c.test == "noninferiority"]
            mg = c.loc[c.test == "margin", "exceeds"] if "exceeds" in c else pd.Series()
            ok = (ni.noninferior == True).all() and (mg == True).all()  # noqa: E712
            holds.append(bool(sup.favors_a.all() and ok))
            against += [f"{a} vs {b}: {x}" for x in sup.metric[sup.favors_b]]
        n = sum(holds)
        status = "supported" if n == len(holds) else "partially supported" if n else "not supported"
        rows.append(
            {
                "hypothesis": h,
                "comparisons": len(holds),
                "holding": n,
                "status": status,
                "contradicted": "; ".join(against),
            }
        )
    return pd.DataFrame(rows)


def arm_summary(m: DictConfig, arms: Arms | None = None) -> pd.DataFrame:
    """Per arm and target: pooled metrics (mean and SD over runs) and the mean chip metrics
    with block bootstrap 95% CIs."""
    r = m.report
    arms = arms or Arms(m)
    p = arms.p
    blocks = p.blocks()
    seed, n_res = int(r.get("seed", 0)), int(r.get("n_resamples", 10_000))
    rows = []
    for label in r.arms:
        for target in r.get("targets") or [r.target]:
            e = run_summaries(arms.name(label), m.seeds, target, r.ckpt)
            if e.empty:
                continue
            row = {"arm": label, "exp": r.arms[label], "target": target, "n_runs": len(e)}
            for k in p.pooled:
                v = e[k] if k in e else pd.Series(dtype=float)
                row[k] = float(v.mean()) if len(v) else np.nan
                row[f"{k}_sd"] = float(v.std(ddof=1)) if len(v) > 1 else np.nan
            chips, _ = arms.chips(label, target=target)
            for k in p.chip:
                if k in chips:
                    mean, low, high = block_mean_ci(chips[k], blocks, seed, n_res)
                    row |= {f"chip_{k}": mean, f"chip_{k}_low": low, f"chip_{k}_high": high}
                    row[f"chip_{k}_n"] = int(chips[k].notna().sum())
            rows.append(row)
    return pd.DataFrame(rows)


def selections(m: DictConfig) -> pd.DataFrame:
    """The candidates of each selection with their mean validation metric over runs."""
    r = m.report
    rows = []
    for sel, spec in (r.get("select") or {}).items():
        seeds = spec.get("seeds", m.seeds)
        target = spec.get("target", r.get("select_on", "val"))

        def value(label: str, seeds=seeds, target=target, metric=spec.metric) -> tuple[float, int]:
            e = run_summaries(run_name(r.arms[label]), seeds, target, r.ckpt)
            return (float(e[metric].mean()), len(e)) if metric in e else (np.nan, 0)

        base, _ = value(spec.baseline)
        vals = {c: value(c) for c in spec.candidates}
        best = max(
            (c for c in vals if not np.isnan(vals[c][0])), key=lambda c: vals[c][0], default=None
        )
        for c, (v, n) in vals.items():
            rows.append(
                {
                    "selection": sel,
                    "candidate": c,
                    "metric": spec.metric,
                    "target": target,
                    "n_runs": n,
                    "value": v,
                    "baseline": spec.baseline,
                    "baseline_value": base,
                    "chosen": c == best,
                    "beats_baseline": bool(v > base) if not np.isnan(v) else False,
                }
            )
    return pd.DataFrame(rows)


def aoi_summary(m: DictConfig, arms: Arms | None = None) -> pd.DataFrame:
    """Mean chip metrics per arm and AOI on the comparison target."""
    arms = arms or Arms(m)
    if not arms.p.aoi:
        return pd.DataFrame()
    aoi = arms.p.blocks().str.split("/").str[0]
    frames = []
    for label in m.report.arms:
        chips, n = arms.chips(label)
        if n == 0:
            continue
        g = chips.groupby(aoi.reindex(chips.index).fillna("unknown"))
        frames.append(g.mean().assign(arm=label, n_chips=g.size()).reset_index(names="aoi"))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


TITLES = {
    "iou": "IoU",
    "completeness": "Completeness",
    "correctness": "Correctness",
    "relaxed_f1": "Relaxed F1",
    "quality": "Quality",
    "cldice": "clDice",
    "apls": "APLS",
    "apls_tile_mean": "Mean APLS",
    "pred_width_px": "Width (px)",
    "miou": "mIoU",
    "miou_tile_mean": "Mean tile mIoU",
    "miou_labeled": "mIoU over labeled layers",
    "iou_surface": "Surface IoU",
    "iou_line": "Line IoU",
    "iou_crossing": "Crossing IoU",
    "iou_stop": "Stop IoU",
    "iou_arrow": "Arrow IoU",
    "line_f1_1px": "Line F1 (1 px)",
    "line_f1_3px": "Line F1 (3 px)",
    "inst_f1_crossing": "Crossing instance F1",
    "inst_f1_stop": "Stop instance F1",
    "inst_f1_arrow": "Arrow instance F1",
}


def spurious(m: DictConfig) -> pd.DataFrame:
    """Track B tiles of `report.target` where a marking layer holds predicted but no labeled
    positives, per arm as the mean over its runs. Such a layer has an IoU of 0, which enters the
    tile mIoU."""
    r, rows = m.report, []
    for arm, exp in r.arms.items():
        counts = []
        for seed in m.seeds:
            t = run_tiles(run_name(exp), int(seed), r.target, r.ckpt)
            if t is None:
                continue
            only = pd.DataFrame(
                {k: (t[f"{k}_tp"] + t[f"{k}_fn"] == 0) & (t[f"{k}_fp"] > 0) for k in MARKINGS}
            )
            counts.append({"tiles": len(t), **only.sum(), "any": only.any(axis=1).sum()})
        if counts:
            rows.append({"arm": arm, "n_runs": len(counts), **pd.DataFrame(counts).mean()})
    return pd.DataFrame(rows)


def _num(v, digits: int = 3) -> str:
    return "" if pd.isna(v) else f"{v:.{digits}f}"


def _ci(mean, low, high) -> str:
    if pd.isna(mean):
        return ""
    if pd.isna(low) and pd.isna(high):  # a constant metric has no bootstrap CI
        return f"{mean:.3f}"
    return f"{mean:.3f} [{_num(low)}, {_num(high)}]"


def _sd(mean, sd) -> str:
    if pd.isna(mean):
        return ""
    return f"{mean:.3f}" if pd.isna(sd) else f"{mean:.3f} ± {sd:.3f}"


def _p(p) -> str:
    if pd.isna(p):
        return ""
    return "< .001" if p < 0.001 else f"{p:.3f}".replace("0.", ".", 1)


def _check(x) -> str:
    return x.test if pd.isna(x.margin) else f"{x.test} ({x.margin:g})"


def _result(x) -> str:
    if x.test == "noninferiority":
        return "non-inferior" if x.noninferior == True else "not shown"  # noqa: E712
    if x.test == "margin":
        return "exceeds margin" if x.exceeds == True else "not shown"  # noqa: E712
    if x.kind == "difference":
        return ""
    return f"favors {x.a}" if x.favors_a else f"favors {x.b}" if x.favors_b else "n.s."


def tables(m: DictConfig, out: dict[str, pd.DataFrame]) -> dict[str, str]:
    """Markdown bodies of the marked report tables, keyed by `<matrix>: <table>`."""
    from orx.data.card import md

    r, bodies, prof = m.report, {}, profile(m)
    s = out["arms"]
    if not s.empty:
        chip = s[s.target == r.target]
        bodies[f"{m.name}: chip metrics"] = md(
            pd.DataFrame(
                {
                    "Arm": chip.arm,
                    "Runs": chip.n_runs,
                    **{
                        TITLES[k]: [
                            _ci(*v)
                            for v in zip(
                                chip.get(f"chip_{k}", np.nan),
                                chip.get(f"chip_{k}_low", np.nan),
                                chip.get(f"chip_{k}_high", np.nan),
                                strict=True,
                            )
                        ]
                        for k in prof.table
                    },
                }
            )
        )
        bodies[f"{m.name}: pooled metrics"] = md(
            pd.DataFrame(
                {
                    "Arm": s.arm,
                    "Target": s.target,
                    "Runs": s.n_runs,
                    **{
                        TITLES[k]: [_sd(a, b) for a, b in zip(s[k], s[f"{k}_sd"], strict=True)]
                        for k in prof.pooled
                    },
                }
            )
        )
    sel = out["selections"]
    if not sel.empty:
        bodies[f"{m.name}: selection"] = md(
            pd.DataFrame(
                {
                    "Selection": sel.selection,
                    "Candidate": sel.candidate,
                    "Runs": sel.n_runs,
                    "Validation value": [_num(v) for v in sel.value],
                    "Baseline": sel.baseline,
                    "Baseline value": [_num(v) for v in sel.baseline_value],
                    "Chosen": np.where(sel.chosen, "yes", ""),
                    "Above baseline": [
                        "" if n == 0 else "yes" if b else "no"
                        for n, b in zip(sel.n_runs, sel.beats_baseline, strict=True)
                    ],
                }
            )
        )
    t = out["comparisons"]
    for kind, title in (("test", "tests"), ("exploratory", "exploratory tests")):
        k = t[t.kind == kind] if not t.empty else t
        if k.empty:
            continue
        p = k.p_holm if kind == "test" else k.p
        bodies[f"{m.name}: {title}"] = md(
            pd.DataFrame(
                {
                    "Hypothesis": k.hypothesis,
                    "Comparison": k.a + " vs " + k.b,
                    "Metric": k.metric.map(TITLES),
                    "Check": [_check(x) for x in k.itertuples()],
                    "Pairs": k.n_pairs,
                    "Dropped": k.n_dropped,
                    "Mean difference [95% CI]": [
                        _ci(*v) for v in zip(k.mean_diff, k.ci_low, k.ci_high, strict=True)
                    ],
                    "Median difference": [_num(v) for v in k.median_diff],
                    "W": [_num(v, 0) for v in k.w],
                    "p (Holm)" if kind == "test" else "p": [_p(v) for v in p],
                    "r": [_num(v, 2) for v in k.r_rb],
                    "Result": [_result(x) for x in k.itertuples()],
                }
            )
        )
    d = t[t.kind == "difference"] if not t.empty else t
    if not d.empty:
        bodies[f"{m.name}: differences"] = md(
            pd.DataFrame(
                {
                    "Comparison": d.a + " vs " + d.b,
                    "Metric": d.metric.map(TITLES),
                    "Pairs": d.n_pairs,
                    "Mean difference [95% CI]": [
                        _ci(*v) for v in zip(d.mean_diff, d.ci_low, d.ci_high, strict=True)
                    ],
                }
            )
        )
    h = out["hypotheses"]
    if not h.empty:
        bodies[f"{m.name}: hypotheses"] = md(
            h.rename(columns=str.capitalize).rename(columns={"Holding": "Comparisons holding"})
        )
    bodies |= _seed_tables(m.name, out, t, h)
    sp = out.get("spurious")
    if sp is not None and not sp.empty:
        names = {k: k.capitalize() for k in MARKINGS} | {"any": "Any marking layer"}
        bodies[f"{m.name}: spurious markings"] = md(
            pd.DataFrame(
                {
                    "Arm": sp.arm,
                    "Runs": sp.n_runs,
                    "Tiles": sp.tiles.map("{:.0f}".format),
                    **{v: sp[k].map("{:.1f}".format) for k, v in names.items()},
                }
            )
        )
    a = out["aoi"]
    if not a.empty:
        cols = [k for k in prof.aoi if k in a]
        bodies[f"{m.name}: per AOI"] = md(
            pd.DataFrame(
                {
                    "Arm": a.arm,
                    "AOI": a.aoi.str.capitalize(),
                    "Chips": a.n_chips,
                    **{TITLES[k]: [_num(v) for v in a[k]] for k in cols},
                }
            )
        )
    return bodies


def _seed_tables(name: str, out: dict, t: pd.DataFrame, h: pd.DataFrame) -> dict[str, str]:
    """The seed-level tests and hypotheses next to the chip-level results."""
    from orx.data.card import md

    sc, sh, bodies = out.get("seed_comparisons"), out.get("seed_hypotheses"), {}
    if sc is None or sc.empty:
        return bodies
    chip = {(x.kind, x.a, x.b, x.metric, x.test): _result(x) for x in t.itertuples()}
    bodies[f"{name}: seed-level tests"] = md(
        pd.DataFrame(
            {
                "Hypothesis": sc.hypothesis,
                "Comparison": sc.a + " vs " + sc.b,
                "Metric": sc.metric.map(TITLES),
                "Check": [_check(x) for x in sc.itertuples()],
                "Runs": [
                    f"{x.n_runs_a} paired" if x.paired else f"{x.n_runs_a} vs {x.n_runs_b}"
                    for x in sc.itertuples()
                ],
                "SD of runs": [
                    f"{_num(a)} vs {_num(b)}" for a, b in zip(sc.sd_a, sc.sd_b, strict=True)
                ],
                "Mean difference [95% CI]": [
                    _ci(*v) for v in zip(sc.mean_diff, sc.ci_low, sc.ci_high, strict=True)
                ],
                "t": [_num(v, 2) for v in sc.t],
                "df": [_num(v, 1) for v in sc.df],
                "p": [_p(x.p_holm if x.kind == "test" else x.p) for x in sc.itertuples()],
                "Family": np.where(sc.kind == "test", "Holm", "exploratory"),
                "Result": [_result(x) for x in sc.itertuples()],
                "Chip-level result": [
                    chip.get((x.kind, x.a, x.b, x.metric, x.test), "") for x in sc.itertuples()
                ],
            }
        )
    )
    if sh is not None and not sh.empty:
        status = dict(zip(h.hypothesis, h.status, strict=True)) if not h.empty else {}
        bodies[f"{name}: seed-level hypotheses"] = md(
            pd.DataFrame(
                {
                    "Hypothesis": sh.hypothesis,
                    "Comparisons": sh.comparisons,
                    "Comparisons holding": sh.holding,
                    "Status": sh.status,
                    "Chip-level status": sh.hypothesis.map(status).fillna(""),
                    "Contradicted": sh.contradicted,
                }
            )
        )
    return bodies


def analyze(m: DictConfig) -> dict[str, pd.DataFrame]:
    """Compute every Phase 3 table of matrix `m` and write it to `results/<matrix>/`."""
    arms = Arms(m)
    t = comparisons(m, arms)
    sc = seed_comparisons(m, arms)
    out = {
        "arms": arm_summary(m, arms),
        "selections": selections(m),
        "comparisons": t,
        "hypotheses": decide(t),
        "seed_comparisons": sc,
        "seed_hypotheses": decide(sc),
        "aoi": aoi_summary(m, arms),
    }
    if m.report.get("kind") in LAYER_KINDS:
        out["spurious"] = spurious(m)
    # The outputs go through the same `results_dir` as the inputs (`orx.report`).
    d = report.results_dir() / m.name
    d.mkdir(parents=True, exist_ok=True)
    for key, df in out.items():
        df.to_csv(d / f"{key}.csv", index=False, lineterminator="\n", float_format="%.6g")
    return out


def figures(m: DictConfig, out: dict[str, pd.DataFrame]) -> list:
    """The figures of `report.figures`, written to `results/<matrix>/figures/`.

    `bars: {reference}` draws the chip metrics of the arms on `target` with their CIs.
    `grid: {a, b, metric, n}` shows the chips at evenly spaced quantiles of the difference b minus
    a, and `failures: {arm, metric, n}` the chips where the arm scores lowest, ties going to the
    chips with more human road. Both use the run with seed `seed` (default 0) for the selection,
    the notes, and the predictions, which they read from the runs directory. A grid is skipped
    when the probabilities are missing.
    """
    from orx import figures as fig
    from orx.config import data_root, load_config
    from orx.paths import runs_dir

    r = m.report
    spec = r.get("figures") or {}
    seed = int(spec.get("seed", 0))
    d = report.results_dir() / m.name / "figures"
    made = []
    if spec.get("bars") is not None and not out["arms"].empty:
        ref = (spec.bars or {}).get("reference")
        made.append(fig.metric_bars(out["arms"], d / "metric_bars.png", r.target, reference=ref))

    def name(label: str) -> str:
        return run_name(r.arms[label])

    def probs(label: str):
        return runs_dir() / name(label) / f"seed{seed}" / f"probs_{_stem(r.target, r.ckpt)}.npz"

    def grid(labels: list[str], ids: list[str], metric: str, path) -> None:
        files = [probs(x) for x in labels]
        missing = [str(f) for f in files if not f.is_file()]
        if missing:
            log.info("skip %s: no probabilities %s", path.name, missing)
            return
        values = {x: run_chips(name(x), seed, r.target, r.ckpt)[metric] for x in labels}
        notes = {
            i: {x: f"{TITLES[metric]} {values[x].get(i, np.nan):.2f}" for x in labels} for i in ids
        }
        root = data_root(load_config(r.arms[labels[0]]))
        arms = list(zip(labels, files, strict=True))
        made.append(fig.chip_grid(ids, root, arms, path, notes=notes))

    g = spec.get("grid")
    if g:
        a = run_chips(name(g.a), seed, r.target, r.ckpt)
        b = run_chips(name(g.b), seed, r.target, r.ckpt)
        if a is not None and b is not None:
            ids = fig.quantile_chips(b[g.metric] - a[g.metric], int(g.get("n", 8)))
            grid([g.a, g.b], ids, g.metric, d / "qualitative_grid.jpg")
    f = spec.get("failures")
    if f:
        tiles = run_tiles(name(f.arm), seed, r.target, r.ckpt)
        if tiles is not None:
            chips = tile_scores(tiles.reset_index()).set_index("id")
            ids = fig.failure_chips(chips[f.metric], int(f.get("n", 8)), tiles["ref_len"])
            grid([f.arm], ids, f.metric, d / "failure_cases.jpg")
    return made


def run(m: DictConfig, doc=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Analyze a matrix, fill its tables in `docs/report.md`, and draw its figures."""
    from orx.data.card import fill
    from orx.paths import repo_root, results_dir
    from orx.report import compute_table

    out = analyze(m)
    doc = doc or repo_root() / "docs" / "report.md"
    if doc.is_file():
        text = doc.read_text(encoding="utf-8")
        bodies = tables(m, out)
        phase = profile(m).phase
        compute = compute_table(results_dir() / phase / "compute.csv")
        if compute:
            bodies[f"{phase}: compute"] = compute
        doc.write_text(fill(text, bodies), encoding="utf-8", newline="\n")
    if m.report.get("figures"):
        figures(m, out)
    return out["arms"], out["comparisons"]
