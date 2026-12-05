"""Tables of `docs/data_card.md` from the committed CSVs in `results/data`.

The card marks each generated table with `<!-- table: <title> -->` and `<!-- /table -->`. `orx card`
replaces the text between both markers and keeps all other text. Prose numbers stay manual.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from orx.paths import data_dir, repo_root, results_dir

NAMES = {
    "vegas": "Vegas",
    "paris": "Paris",
    "shanghai": "Shanghai",
    "khartoum": "Khartoum",
    "moscow": "Moscow",
    "mumbai": "Mumbai",
    "all": "All",
    "total": "Total",
}
ORDER = list(NAMES)
MARKER = re.compile(r"(<!-- table: (.+?) -->\n)(.*?)(<!-- /table -->)", re.DOTALL)


def md(df: pd.DataFrame) -> str:
    """A pipe table without index."""
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def _n(v) -> str:
    return f"{int(v):,}"


def _pct(v) -> str:
    return "" if pd.isna(v) else f"{100 * v:.1f}%"


def _km(v) -> str:
    return f"{v:,.1f}"


def _signed(v) -> str:
    return "" if pd.isna(v) else f"{round(v, 2) + 0.0:+.2f}"  # + 0.0 avoids -0.00


def _plain(v) -> str:
    return "" if pd.isna(v) else f"{v:.2f}"


def _by_order(df: pd.DataFrame, *keys: str) -> pd.DataFrame:
    order = df.assign(_o=df["aoi"].map(ORDER.index))
    return order.sort_values(["_o", *keys], kind="stable").drop(columns="_o")


def osm_tables(osm: pd.DataFrame) -> dict[str, str]:
    dated = _by_order(osm[osm["snapshot"] == "date"]).set_index("aoi")
    now = osm[osm["snapshot"] == "now"].set_index("aoi").loc[dated.index]
    d, c = dated["n_ways"].to_numpy(), now["n_ways"].to_numpy()
    out = pd.DataFrame(
        {
            "AOI": [NAMES[a] for a in dated.index],
            "Imagery date": dated["date"].to_numpy(),
            "Query area (km²)": [_km(v) for v in dated["area_km2"]],
            "Ways at imagery date": [_n(v) for v in d],
            "Ways at current date": [_n(v) for v in c],
            "Ratio": [f"{b / a:.2f}" for a, b in zip(d, c, strict=True)],
        }
    )
    out.loc[len(out)] = [
        "Total",
        "",
        _km(dated["area_km2"].sum()),
        _n(d.sum()),
        _n(c.sum()),
        f"{c.sum() / d.sum():.2f}",
    ]
    return {"OSM snapshots": md(out)}


def chip_tables(counts: pd.DataFrame, chips: pd.DataFrame) -> dict[str, str]:
    wide = counts.pivot(index="aoi", columns="split")
    aois = [a for a in ORDER if a in wide.index]
    t = pd.DataFrame({"aoi": aois})
    for split in ["train", "val", "test"]:
        t[split] = [wide.loc[a, ("chips", split)] for a in aois]
    t["train_ready"] = [wide.loc[a, ("train_ready", "train")] for a in aois]
    t["val_ready"] = [wide.loc[a, ("eval_ready", "val")] for a in aois]
    t["test_ready"] = [wide.loc[a, ("eval_ready", "test")] for a in aois]
    t.loc[len(t)] = ["total", *t.drop(columns="aoi").sum().tolist()]
    t["aoi"] = t["aoi"].map(NAMES)
    t.columns = [
        "AOI",
        "Train chips",
        "Val chips",
        "Test chips",
        "Train, usable for OSM training",
        "Val, usable for evaluation",
        "Test, usable for evaluation",
    ]
    for col in t.columns[1:]:
        t[col] = t[col].map(_n)
    cols = ["chips", "has_human", "pass_valid", "pass_tile_filter"]
    f = counts.groupby("aoi")[cols].sum().loc[aois]
    f.loc["total"] = f.sum()
    f = f.reset_index()
    f["aoi"] = f["aoi"].map(NAMES)
    f.columns = ["AOI", "Chips", "With human labels", "Valid fraction ≥ 0.25", "Tile filter"]
    for col in f.columns[1:]:
        f[col] = f[col].map(_n)

    def row(name: str, v: pd.Series) -> list[str]:
        below = [_n((v < x).sum()) for x in (0.25, 0.6, 0.01)]
        return [name, _n(v.count()), f"{v.mean():.3f}", f"{v.median():.3f}", *below]

    rows = [row(NAMES[a], chips.loc[chips["aoi"] == a, "valid_frac"]) for a in aois]
    rows.append(row("All", chips["valid_frac"]))
    vcols = ["AOI", "Processed chips", "Mean", "Median", "Below 0.25", "Below 0.6", "Below 0.01"]
    return {
        "Chip counts": md(t),
        "Filters": md(f),
        "Valid fraction": md(pd.DataFrame(rows, columns=vcols)),
    }


def noise_tables(nz: pd.DataFrame, per_chip: pd.DataFrame, min_matched: int = 50) -> dict[str, str]:
    nz = _by_order(nz)
    snaps = [("date", "date"), ("now", "current")]
    nt = pd.DataFrame(
        {
            "AOI": nz["aoi"].map(NAMES),
            "Train chips": nz["chips"].map(_n),
            "Human (km)": nz["human_km"].map(_km),
        }
    )
    for snap, label in snaps:
        nt[f"OSM {label} (km)"] = nz[f"osm_{snap}_km"].map(_km)
        nt[f"Omission {label}"] = nz[f"omission_{snap}"].map(_pct)
        nt[f"Commission {label}"] = nz[f"commission_{snap}"].map(_pct)
    nt["Added"] = nz["added_since_date"].map(_pct)
    nt["Removed"] = nz["removed_since_date"].map(_pct)
    dt = pd.DataFrame({"AOI": nz["aoi"].map(NAMES)})
    for kind in ("omission", "commission"):
        for snap, label in snaps:
            near = nz[f"{kind}_{snap}"] - nz[f"{kind}_far_{snap}"]
            dt[f"{kind.capitalize()} {label}, 3 to 10 m"] = near.map(_pct)
            dt[f"{kind.capitalize()} {label}, beyond 10 m"] = nz[f"{kind}_far_{snap}"].map(_pct)
    per_aoi = nz[nz["aoi"] != "all"]
    ot = pd.DataFrame({"AOI": per_aoi["aoi"].map(NAMES)})
    for snap, label in snaps:
        ot[f"Offset {label} (m)"] = per_aoi[f"offset_median_{snap}_m"].map(_plain)
        ot[f"Shift east {label} (m)"] = per_aoi[f"shift_east_{snap}_m"].map(_signed)
        ot[f"Shift north {label} (m)"] = per_aoi[f"shift_north_{snap}_m"].map(_signed)
    pc = per_chip[per_chip["matched_now"] >= min_matched]
    mag = (pc["shift_east_now_m"] ** 2 + pc["shift_north_now_m"] ** 2) ** 0.5
    rows = []
    for a, m in mag.groupby(pc["aoi"]):
        q = m.quantile([0.25, 0.5, 0.75, 0.9]).to_numpy()
        rows.append([a, _n(len(m)), *(f"{v:.2f}" for v in q), _pct((m > 2).mean())])
    st = _by_order(pd.DataFrame(rows, columns=["aoi", "n", "q25", "q50", "q75", "q90", "above"]))
    st["aoi"] = st["aoi"].map(NAMES)
    st.columns = [
        "AOI",
        "Chips",
        "25th pct (m)",
        "Median (m)",
        "75th pct (m)",
        "90th pct (m)",
        "Above 2 m",
    ]
    return {
        "Noise": md(nt),
        "Distance classes": md(dt),
        "Offsets": md(ot),
        "Chip shifts": md(st),
    }


def class_tables(cl: pd.DataFrame, snapshot: str = "now") -> dict[str, str]:
    """Commission by OSM class group; 3 to 10 m share by the `oneway` tag of the nearest way."""
    cl = _by_order(cl[cl["snapshot"] == snapshot], "side", "by", "key")
    osm = cl[(cl["side"] == "osm") & (cl["by"] == "class")]
    ct = pd.DataFrame(
        {
            "AOI": osm["aoi"].map(NAMES),
            "Class group": osm["key"],
            "Share of OSM length": osm["share"].map(_pct),
            "Commission, 3 to 10 m": osm["near"].map(_pct),
            "Commission, beyond 10 m": osm["far"].map(_pct),
        }
    )
    hum = cl[(cl["side"] == "human") & (cl["by"] == "oneway")].pivot(index="aoi", columns="key")
    aois = [a for a in ORDER if a in hum.index]
    ot = pd.DataFrame(
        {
            "AOI": [NAMES[a] for a in aois],
            "Matched length with a one-way nearest way": [
                _pct(hum.loc[a, ("share", "oneway")]) for a in aois
            ],
            "3 to 10 m, one-way nearest way": [_pct(hum.loc[a, ("near", "oneway")]) for a in aois],
            "3 to 10 m, two-way nearest way": [_pct(hum.loc[a, ("near", "two-way")]) for a in aois],
        }
    )
    return {"Commission by class": md(ct), "Nearest way": md(ot)}


def size_table(processed: pd.DataFrame) -> str:
    g = processed.groupby("aoi")
    aois = [a for a in ORDER if a in g.groups]
    st = pd.DataFrame({"AOI": [NAMES[a] for a in aois]})
    for col, name in (("width", "Width (px)"), ("height", "Height (px)")):
        st[name] = [f"{g[col].min()[a]} to {g[col].max()[a]}" for a in aois]
    return md(st)


def tables(res: Path, processed: Path | None = None) -> dict[str, str]:
    """All card tables that the files in `res` and, if present, `processed` support."""
    out = osm_tables(pd.read_csv(res / "osm_snapshots.csv"))
    out |= chip_tables(pd.read_csv(res / "chip_counts.csv"), pd.read_csv(res / "chips.csv"))
    per_chip = pd.read_csv(res / "noise_per_chip.csv")
    out |= noise_tables(pd.read_csv(res / "noise_osm_vs_human.csv"), per_chip)
    out |= class_tables(pd.read_csv(res / "noise_by_class.csv"))
    if processed is not None and processed.is_file():
        out["Sizes"] = size_table(pd.read_parquet(processed, columns=["aoi", "width", "height"]))
    return out


def fill(text: str, bodies: dict[str, str]) -> str:
    """Replace the body of every marked table with a known title; keep all other text."""

    def sub(m: re.Match) -> str:
        title = m.group(2)
        body = bodies.get(title)
        return m.group(0) if body is None else f"{m.group(1)}{body}\n{m.group(4)}"

    return MARKER.sub(sub, text)


def run(card: Path | None = None) -> list[str]:
    """Rewrite the marked tables of the data card; return the titles left unchanged."""
    card = card or repo_root() / "docs" / "data_card.md"
    bodies = tables(results_dir() / "data", data_dir() / "track_a" / "processed.parquet")
    text = card.read_text(encoding="utf-8")
    card.write_text(fill(text, bodies), encoding="utf-8", newline="\n")
    return [m.group(2) for m in MARKER.finditer(text) if m.group(2) not in bodies]
