"""Figures for data checks and reports."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

# Okabe-Ito colours: readable for common colour vision deficiencies.
# OSM is drawn first, so overlap with the human label shows as a mixed colour.
OVERLAYS = {"osm_now_fixed": "#0072B2", "human_fixed": "#F0E442"}
LEGEND = {"human_fixed": "SpaceNet human label", "osm_now_fixed": "OSM label (current)"}


def qa_mosaic(
    chips: pd.DataFrame,
    root: Path,
    out: Path,
    per_aoi: int = 4,
    cols: int = 6,
    seed: int = 0,
    overlays: dict[str, str] = OVERLAYS,
    alpha: float = 0.55,
) -> Path:
    """Random chips per AOI with label overlays, saved as one image."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgb
    from matplotlib.patches import Patch

    picks = chips.groupby("aoi", group_keys=False).apply(
        lambda g: g.sample(n=min(per_aoi, len(g)), random_state=seed)
    )
    rows = int(np.ceil(len(picks) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.5 * cols, 3.5 * rows + 0.6), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, chip in zip(axes.flat, picks.itertuples(), strict=False):
        with rasterio.open(root / "images" / f"{chip.id}.tif") as src:
            ax.imshow(np.moveaxis(src.read(), 0, -1))
        for name, colour in overlays.items():
            path = root / "labels" / name / f"{chip.id}.tif"
            if not path.is_file():
                continue
            with rasterio.open(path) as src:
                road = src.read(1) == 1
            layer = np.zeros((*road.shape, 4))
            layer[road] = (*to_rgb(colour), alpha)
            ax.imshow(layer)
        ax.set_title(chip.id.removeprefix("AOI_"), fontsize=8)
    handles = [Patch(color=c, label=LEGEND.get(n, n)) for n, c in overlays.items()]
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.6 / (3.5 * rows + 0.6)))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110, pil_kwargs={"quality": 85})
    plt.close(fig)
    return out
