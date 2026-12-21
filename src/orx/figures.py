"""Report figures: metric bars with confidence intervals, profiles around the road centers, and
qualitative chip grids.

All figures use the Okabe-Ito palette. The chip selections are deterministic: `quantile_chips`
spreads the chips evenly over the sorted differences of two arms, and `failure_chips` takes the
lowest values, with ties going to the chips with more human road.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

HUMAN = "#F0E442"
PRED = "#0072B2"
BAR = "#0072B2"
REF = "#555555"
GRID = "#DDDDDD"


def _save(fig, out: Path) -> Path:
    """Save as PNG and PDF without a creation date, so an unchanged figure gives equal files."""
    import matplotlib.pyplot as plt

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    fig.savefig(out.with_suffix(".pdf"), metadata={"CreationDate": None})
    plt.close(fig)
    return out


def metric_bars(
    arms: pd.DataFrame,
    out: Path,
    target: str = "test",
    metrics=("iou", "relaxed_f1", "cldice", "apls"),
    reference: str | None = None,
) -> Path:
    """Draw one horizontal bar panel per metric with 95% CIs, saved as PNG and PDF."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from orx.analysis import TITLES

    df = arms[arms["target"] == target].reset_index(drop=True)
    keys = [k for k in metrics if f"chip_{k}" in df.columns]
    if not keys:
        raise ValueError("no requested metric column found in arms")
    n = len(df)
    ypos = np.arange(n)[::-1]
    fig, axes = plt.subplots(
        1, len(keys), figsize=(2.6 * len(keys), 0.35 * n + 1.0), sharey=True, squeeze=False
    )
    for i, (ax, k) in enumerate(zip(axes[0], keys, strict=True)):
        mean = df[f"chip_{k}"].to_numpy(float)
        low = df.get(f"chip_{k}_low", pd.Series(np.nan, index=df.index)).to_numpy(float)
        high = df.get(f"chip_{k}_high", pd.Series(np.nan, index=df.index)).to_numpy(float)
        ok = np.isfinite(mean)
        ax.barh(ypos[ok], mean[ok], height=0.6, color=BAR)
        ci = ok & np.isfinite(low) & np.isfinite(high)
        ax.errorbar(
            mean[ci],
            ypos[ci],
            xerr=np.vstack([mean[ci] - low[ci], high[ci] - mean[ci]]),
            fmt="none",
            ecolor="black",
            elinewidth=1,
            capsize=2,
        )
        finite = np.concatenate([high[np.isfinite(high)], mean[ok]])
        top = min(1.0, 1.1 * finite.max()) if finite.size else 1.0
        ax.set_xlim(0, top if top > 0 else 1.0)
        if reference is not None and (df["arm"] == reference).any():
            ref_mean = mean[(df["arm"] == reference).to_numpy().argmax()]
            if np.isfinite(ref_mean):
                ax.axvline(ref_mean, color=REF, linewidth=0.8, linestyle="--")
        ax.set_title(TITLES.get(k, k), fontsize=9)
        ax.set_xlabel("Mean over chips (95% CI)", fontsize=8)
        ax.set_yticks(ypos)
        if i == 0:
            ax.set_yticklabels(df["arm"].tolist(), fontsize=8)
        ax.tick_params(axis="x", labelsize=7)
        ax.set_axisbelow(True)
        ax.xaxis.grid(True, color=GRID, linewidth=0.5)
        ax.yaxis.grid(False)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return _save(fig, out)


def profile_lines(df: pd.DataFrame, out: Path, max_px: int = 20) -> Path:
    """One panel per target of `orx.offsets.curves`: each profile divided by its value at the
    centerline and averaged over the seeds, saved as PNG and PDF."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from orx.report import TITLES

    styles = {"control": (REF, "--"), "training": ("#D55E00", "-")}
    colors = iter((PRED, "#009E73"))
    styles |= {s: (next(colors), "-") for s in df["source"].unique() if s not in styles}
    targets = list(dict.fromkeys(df["target"]))
    size = (1.9 * len(targets), 2.3)
    fig, axes = plt.subplots(
        1, len(targets), figsize=size, sharey=True, squeeze=False, layout="constrained"
    )
    for ax, target in zip(axes[0], targets, strict=True):
        for source, (color, line) in styles.items():
            d = df[(df["target"] == target) & (df["source"] == source)]
            share = d.pivot_table(index="distance_px", columns="seed", values="share", dropna=False)
            y = (share / share.iloc[0]).mean(axis=1)
            ax.plot(y.index, y, color=color, linestyle=line, linewidth=2, label=TITLES.get(source))
        ax.set_title(f"{TITLES.get(target, target).split(',')[0]} held out", fontsize=9)
        ax.set_xlim(0, max_px)
        ax.set_ylim(0, 1.05)
        ax.set_yticks([0, 0.5, 1])
        ax.tick_params(labelsize=7)
        ax.grid(True, color=GRID, linewidth=0.5)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].set_ylabel("Share of the value at the center", fontsize=8)
    fig.supxlabel("Distance from the centerline (px)", fontsize=8)
    handles, labels = axes[0][0].get_legend_handles_labels()
    place = {"loc": "outside upper center", "ncols": len(labels)}
    fig.legend(handles, labels, fontsize=8, frameon=False, **place)
    return _save(fig, out)


def quantile_chips(diff: pd.Series, n: int = 8) -> list[str]:
    """Pick n chips spread evenly over the sorted differences."""
    s = diff.dropna()
    order = sorted(zip(s.to_numpy(), s.index.astype(str), strict=True))
    ids = [c for _, c in order]
    if len(ids) < n:
        return ids
    pos = [round((i + 0.5) / n * (len(ids) - 1)) for i in range(n)]
    assert len(set(pos)) == n
    return [ids[p] for p in pos]


def failure_chips(values: pd.Series, n: int = 8, length: pd.Series | None = None) -> list[str]:
    """Pick the n lowest chips, breaking ties by longer human road length, then id."""
    s = values.dropna()
    rows = []
    for cid, v in s.items():
        ln = 0.0
        if length is not None and cid in length.index and pd.notna(length[cid]):
            ln = float(length[cid])
        rows.append((float(v), -ln, str(cid)))
    return [r[2] for r in sorted(rows)[:n]]


def chip_grid(
    ids: list[str],
    data_root: Path,
    arms: list[tuple[str, Path]],
    out: Path,
    threshold: float = 0.5,
    notes: dict[str, dict[str, str]] | None = None,
    label_set: str = "human_fixed",
) -> Path:
    """Show image, human label, and one prediction overlay per arm for each chip.

    The overlays lie on a grayscale copy of the image. Blue roofs in the Mumbai chips looked like
    the blue prediction overlay on the color image."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgb
    from matplotlib.patches import Patch
    from skimage.color import rgb2gray

    data_root = Path(data_root)
    notes = notes or {}
    titles = ["Image", "Human label", *[a for a, _ in arms]]
    nrow, ncol = len(ids), len(titles)
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.2 * ncol, 2.2 * nrow + 0.5), squeeze=False)

    def overlay(mask: np.ndarray, colour: str) -> np.ndarray:
        layer = np.zeros((*mask.shape, 4))
        layer[mask] = (*to_rgb(colour), 0.6)
        return layer

    files = [np.load(p) for _, p in arms]
    try:
        for r, cid in enumerate(ids):
            with rasterio.open(data_root / "images" / f"{cid}.tif") as src:
                img = np.moveaxis(src.read(), 0, -1)
            gray = rgb2gray(img[..., :3])
            with rasterio.open(data_root / "labels" / label_set / f"{cid}.tif") as src:
                human = src.read(1) == 1
            for c, title in enumerate(titles):
                ax = axes[r, c]
                if c == 0:
                    ax.imshow(img)
                else:
                    ax.imshow(gray, cmap="gray", vmin=0, vmax=1)
                missing = False
                if c >= 1:
                    ax.imshow(overlay(human, HUMAN))
                if c >= 2:
                    npz = files[c - 2]
                    if cid in npz.files:
                        prob = npz[cid]
                        ax.imshow(overlay(prob > threshold * 255, PRED))
                    else:
                        missing = True
                ax.set_xticks([])
                ax.set_yticks([])
                if r == 0:
                    ax.set_title(title, fontsize=8)
                if c == 0:
                    ax.set_ylabel(cid.removeprefix("AOI_"), fontsize=7)
                note = notes.get(cid, {}).get(title)
                if note is not None:
                    ax.set_xlabel(note, fontsize=7)
                elif missing:
                    ax.set_xlabel("no prediction", fontsize=7)
    finally:
        for f in files:
            f.close()
    handles = [
        Patch(color=HUMAN, label="Human label"),
        Patch(color=PRED, label=f"Prediction (p > {threshold:g})"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.4 / (2.2 * nrow + 0.5)))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    kw = {"pil_kwargs": {"quality": 85}} if out.suffix.lower() in (".jpg", ".jpeg") else {}
    fig.savefig(out, dpi=150, **kw)
    plt.close(fig)
    return out
