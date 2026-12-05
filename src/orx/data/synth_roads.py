"""Synthetic road tiles for `orx smoke` and the tests.

Each tile shows smooth textured ground with light gray road polylines. The mask holds every
road rasterized as a 5 px line, the label convention of Bonafilia et al. (2019).
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin

SPLITS = ("train", "val", "test")


def _polyline(rng: np.random.Generator, size: int) -> np.ndarray:
    p = rng.uniform(0, size, 2)
    angle = rng.uniform(0, 2 * np.pi)
    pts = [p]
    for _ in range(rng.integers(3, 6)):
        angle += rng.normal(0, 0.4)
        p = p + 0.35 * size * np.array([np.cos(angle), np.sin(angle)])
        pts.append(p)
    return np.round(np.array(pts)).astype(np.int32).reshape(-1, 1, 2)


def make_tile(
    rng: np.random.Generator, size: int = 128, label_width: int = 5
) -> tuple[np.ndarray, np.ndarray]:
    """Return an (H, W, 3) uint8 image and an (H, W) uint8 mask with values 0 and 1."""
    noise = cv2.GaussianBlur(rng.normal(0, 25, (size, size, 3)).astype(np.float32), (0, 0), 6)
    ground = rng.uniform(60, 140, 3) + noise + rng.normal(0, 6, (size, size, 3))
    img = np.clip(ground, 0, 255).astype(np.uint8)
    mask = np.zeros((size, size), np.uint8)
    for _ in range(rng.integers(2, 5)):
        pts = _polyline(rng, size)
        gray = int(rng.uniform(150, 200))
        width = int(rng.integers(6, 11))
        cv2.polylines(img, [pts], False, (gray, gray, gray), thickness=width, lineType=cv2.LINE_AA)
        cv2.polylines(mask, [pts], False, 1, thickness=label_width, lineType=cv2.LINE_8)
    return img, mask


def _write(path: Path, array: np.ndarray, gsd: float) -> None:
    bands = array.transpose(2, 0, 1) if array.ndim == 3 else array[None]
    profile = {
        "driver": "GTiff",
        "height": bands.shape[1],
        "width": bands.shape[2],
        "count": bands.shape[0],
        "dtype": "uint8",
        "crs": "EPSG:3857",
        "transform": from_origin(0, bands.shape[1] * gsd, gsd, gsd),
        "compress": "deflate",
    }
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(bands)


def make_dataset(
    root: Path,
    counts: dict[str, int] | None = None,
    size: int = 128,
    seed: int = 0,
    gsd: float = 0.6,
) -> Path:
    """Write GeoTIFF tiles and `manifest.csv` under `root`. Existing tiles are kept."""
    counts = counts or {"train": 16, "val": 4, "test": 4}
    root = Path(root)
    (root / "images").mkdir(parents=True, exist_ok=True)
    (root / "masks").mkdir(parents=True, exist_ok=True)
    rows = []
    for split in SPLITS:
        for k in range(counts.get(split, 0)):
            tile_id = f"{split}_{k:03d}"
            image, mask = f"images/{tile_id}.tif", f"masks/{tile_id}.tif"
            if not ((root / image).is_file() and (root / mask).is_file()):
                rng = np.random.default_rng([seed, SPLITS.index(split), k])
                img, m = make_tile(rng, size)
                _write(root / image, img, gsd)
                _write(root / mask, m, gsd)
            rows.append({"id": tile_id, "image": image, "mask": mask, "split": split})
    manifest = root / "manifest.csv"
    pd.DataFrame(rows).to_csv(manifest, index=False)
    return manifest
