"""E-A10: the effects of two types of OSM label error in a 2 x 2 design (`docs/preregistration.md`).

Each arm of `report.arms` holds the human state (0) or the OSM state (1) of two factors: `offset`,
the position of the roads that both sources share, and `roads`, the set of roads. The main effect
of a factor is the mean of its two differences, OSM minus human, one at each state of the other
factor. Both main effects add up to the difference between the arm with both errors and the arm
without them, so each has a share of it. Their difference, `offset` minus `roads`, equals the
difference between the two arms with one error. The interaction is the effect of `offset` with the
OSM set of roads minus its effect with the human set.

The unit is the training run. The value of a run is its median local width (`orx.width`, lane bin
`all`), or the mean of a chip metric over the chips where every arm is defined. `report.width` maps
each threshold setting (`default` for 0.5, or the tag of the tuned evaluation) to the matrix with
its widths. `report.tests` names the Holm families. A family holds the tests of both main effects
and of their difference (`TESTED`) on its outcomes at one threshold setting. The outcomes in
`report.descriptive` have no test.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from omegaconf import DictConfig

from orx.analysis import _p, arm_runs
from orx.report import run_name
from orx.stats import contrast, holm
from orx.width import column, load_runs

FACTORS = {"offset": "Offsets", "roads": "Missing and extra roads"}
TESTED = FACTORS | {"difference": "Offsets minus roads"}
OUTCOMES = {
    "width": ("Median width (px)", 2),
    "iou": ("IoU", 3),
    "apls": ("APLS", 3),
    "completeness": ("Completeness", 3),
    "correctness": ("Correctness", 3),
}


def weights(arms: DictConfig) -> dict[str, np.ndarray]:
    """Weights of the arms in the main effects, their difference, the interaction, and the total
    difference."""
    s = np.array([[2 * int(a[f]) - 1 for f in FACTORS] for a in arms.values()])  # -1 human, 1 OSM
    if len({tuple(x) for x in s}) != 4 or len(s) != 4:
        raise ValueError("the design needs one arm for each of the four combinations")
    main = dict(zip(FACTORS, s.T / 2, strict=True))
    difference = main["offset"] - main["roads"]
    total = s.sum(axis=1) / 2
    return main | {"difference": difference, "interaction": s.prod(axis=1), "total": total}


def outcomes(m: DictConfig) -> list[str]:
    return [o for family in m.report.tests.values() for o in family] + list(m.report.descriptive)


def run_values(m: DictConfig) -> pd.DataFrame:
    """One row per threshold setting, outcome, arm, and seed, from `results/runs`."""
    from orx.ablate import load_matrix

    r = m.report
    rows = []
    for setting, matrix in r.width.items():
        tag = None if setting == "default" else setting
        w = load_runs(load_matrix(matrix))
        w = w[(w["lanes"] == "all") & (w["column"] == (tag or column(0.5)))]
        rows += [(setting, "width", x.group, int(x.seed), x.median) for x in w.itertuples()]
        runs = {
            arm: arm_runs(run_name(a.exp), m.seeds, r.target, r.ckpt, tag)
            for arm, a in r.arms.items()
        }
        for metric in (o for o in outcomes(m) if o != "width"):
            means = {
                arm: pd.concat(list(fs.values())).groupby(level=0)[metric].mean()
                for arm, fs in runs.items()
            }
            ids = pd.concat(means, axis=1).dropna().index
            for arm, fs in runs.items():
                rows += [
                    (setting, metric, arm, seed, f[metric].reindex(ids).mean())
                    for seed, f in fs.items()
                ]
    return pd.DataFrame(rows, columns=["threshold", "outcome", "arm", "seed", "value"])


def effects(values: pd.DataFrame, m: DictConfig) -> pd.DataFrame:
    """Every effect of `weights` per threshold setting and outcome. `p_holm` adjusts the tests of
    a family."""
    r = m.report
    w = weights(r.arms)
    rows = []
    for (setting, outcome), v in values.groupby(["threshold", "outcome"], sort=False):
        groups = [v.loc[v["arm"] == arm, "value"].to_numpy() for arm in r.arms]
        total = contrast(groups, w["total"])["estimate"]
        for name, x in w.items():
            res = contrast(groups, x)
            share = res["estimate"] / total if name in FACTORS else np.nan
            runs = sum(len(g) for g in groups)
            row = {"threshold": setting, "outcome": outcome, "effect": name, "runs": runs}
            rows.append(row | res | {"share": share})
    df = pd.DataFrame(rows).assign(family="", p_holm=np.nan)
    for setting in r.width:
        for family, names in r.tests.items():
            sel = (df["threshold"] == setting) & df["outcome"].isin(list(names))
            sel &= df["effect"].isin(list(TESTED))
            df.loc[sel, "family"] = family
            df.loc[sel, "p_holm"] = holm(df.loc[sel, "p"].to_numpy(), float(r.alpha))
    return df


def _table(head: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    return "\n".join(lines + ["| " + " | ".join(row) + " |" for row in rows])


def label_table(labels: pd.DataFrame) -> str:
    """Markdown body: road length per city and source in the training chips, and the shares that
    only one source has."""
    from orx.report import TITLES

    cols = ["human_shared_m", "human_only_m", "osm_shared_m", "osm_only_m"]
    km = labels.groupby("aoi")[cols].sum() / 1e3
    km["chips"] = labels.groupby("aoi").size()
    km.loc["all"] = km.sum()
    rows = []
    for aoi, x in km.iterrows():
        human, osm = x.human_shared_m + x.human_only_m, x.osm_shared_m + x.osm_only_m
        cells = ["All" if aoi == "all" else TITLES.get(aoi, aoi), f"{x.chips:,.0f}"]
        cells += [f"{human:,.0f}", f"{x.human_only_m / human:.1%}"]
        cells += [f"{osm:,.0f}", f"{x.osm_only_m / osm:.1%}"]
        rows.append([*cells, f"{x.osm_shared_m / x.human_shared_m:.2f}"])
    head = ["City", "Chips", "Human roads (km)", "Missing in OSM", "OSM roads (km)", "Only in OSM"]
    return _table([*head, "Shared length, OSM to human"], rows)


def arm_table(values: pd.DataFrame, m: DictConfig, setting: str) -> str:
    """Markdown body: mean ± SD over the runs of every outcome per arm."""
    names = outcomes(m)
    v = values[values["threshold"] == setting].groupby(["arm", "outcome"])["value"]
    mean, sd = v.mean(), v.std()
    source = ("Human", "OSM")
    rows = []
    for arm, a in m.report.arms.items():
        cells = [arm, source[int(a.offset)], source[int(a.roads)]]
        for o in names:
            k = OUTCOMES[o][1]
            cells.append(f"{mean[arm, o]:.{k}f} ± {sd[arm, o]:.{k}f}")
        rows.append(cells)
    return _table(["Arm", "Position", "Roads", *(OUTCOMES[o][0] for o in names)], rows)


def effect_table(df: pd.DataFrame, setting: str) -> str:
    """Markdown body: both main effects, their difference, and the interaction per outcome. Only
    tested effects show t, df, and p."""
    rows = []
    for r in df[(df["threshold"] == setting) & (df["effect"] != "total")].itertuples():
        title, k = OUTCOMES[r.outcome]
        tested = [f"{r.t:.2f}", f"{r.df:.1f}", _p(r.p_holm)] if r.family else [""] * 3
        difference = f"{r.estimate:.{k}f} [{r.ci_low:.{k}f}, {r.ci_high:.{k}f}]"
        share = f"{r.share:.0%}" if r.effect in FACTORS else ""
        rows.append([title, TESTED.get(r.effect, "Interaction"), difference, *tested, share])
    head = ["Outcome", "Effect", "Difference [95% CI]", "t", "df", "p (Holm)", "Share"]
    return _table(head, rows)


def report(m: DictConfig, doc=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Write `values.csv` and `effects.csv` to `results/<name>` and fill the tables `<name>:
    labels`, `<name>: arms`, and `<name>: effects` of `docs/report.md`, the last two also for
    every other threshold setting (`<name>: arms <setting>`)."""
    from orx.data.card import fill
    from orx.paths import repo_root, results_dir

    out = results_dir() / m.name
    out.mkdir(parents=True, exist_ok=True)
    values = run_values(m)
    df = effects(values, m)
    for name, frame in {"values": values, "effects": df}.items():
        frame.to_csv(out / f"{name}.csv", index=False, lineterminator="\n", float_format="%.6g")
    doc = doc or repo_root() / "docs" / "report.md"
    if doc.is_file():
        body = {}
        if (out / "labels.csv").is_file():
            body[f"{m.name}: labels"] = label_table(pd.read_csv(out / "labels.csv"))
        for setting in m.report.width:
            end = "" if setting == "default" else f" {setting}"
            body[f"{m.name}: arms{end}"] = arm_table(values, m, setting)
            body[f"{m.name}: effects{end}"] = effect_table(df, setting)
        text = fill(doc.read_text(encoding="utf-8"), body)
        doc.write_text(text, encoding="utf-8", newline="\n")
    return values, df
