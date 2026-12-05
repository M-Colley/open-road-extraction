"""DeepGlobe 2018 road extraction, labeled train split: 6,226 tiles of 1024 px at 0.5 m GSD.

Source: the Kaggle mirror balraj98/deepglobe-road-extraction-dataset, downloaded with kagglehub.
This needs Kaggle credentials. The data is limited to research and non-commercial use and is never
redistributed. `prepare` resamples the tiles to 0.6 m GSD and splits them into train, val, and
test by a seeded hash of the tile id.
"""

from __future__ import annotations

import logging
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from orx.data.download import MANIFEST_COLUMNS, _hashes, _write_manifest
from orx.data.massachusetts import read_tif, resample_pair, write_tif
from orx.paths import data_dir, results_dir

log = logging.getLogger(__name__)
HANDLE = "balraj98/deepglobe-road-extraction-dataset"
NATIVE_GSD = 0.5
TARGET_GSD = 0.6
N_TRAIN = 6226
COLUMNS = ["id", "image", "mask", "split"]
# The validation and test masks of the challenge were never released, so the labeled train tiles
# are split into train, val (checkpoint selection), and test (in-domain reference).
SPLIT_SEED = 0
SPLIT_FRACTIONS = (0.8, 0.1, 0.1)


def raw_dir() -> Path:
    return data_dir() / "raw" / "deepglobe"


def out_dir() -> Path:
    return data_dir() / "deepglobe"


def has_credentials() -> bool:
    cfg = Path(os.environ.get("KAGGLE_CONFIG_DIR", Path.home() / ".kaggle"))
    return (
        (cfg / "kaggle.json").is_file()
        or (cfg / "access_token").is_file()
        or bool(os.environ.get("KAGGLE_API_TOKEN"))
        or bool(os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"))
    )


def train_pairs(root: Path) -> list[tuple[str, Path, Path]]:
    """Return (id, sat jpg, mask png) for every labeled tile under `root`."""
    pairs = []
    for mask in sorted(root.rglob("*_mask.png")):
        id_ = mask.name.removesuffix("_mask.png")
        sat = mask.with_name(f"{id_}_sat.jpg")
        if sat.is_file():
            pairs.append((id_, sat, mask))
    return pairs


def binarize(mask: np.ndarray) -> np.ndarray:
    """Road = 1, background = 0 (threshold 128). mask: (H, W) or (H, W, C)."""
    m = mask if mask.ndim == 2 else mask.max(axis=-1)
    return (m >= 128).astype(np.uint8)


def _write_hashes(workers: int, verify: bool, force: bool) -> pd.DataFrame:
    manifest = results_dir() / "data" / "manifest_deepglobe.csv"
    root = raw_dir()
    old = pd.DataFrame(columns=MANIFEST_COLUMNS[1:])
    if manifest.is_file() and not (verify or force):
        old = pd.read_csv(manifest, dtype={"etag": str}, keep_default_na=False).set_index("path")

    def keep(p: Path) -> bool:  # skips partial files and kagglehub markers such as .complete/
        hidden = any(part.startswith(".") for part in p.relative_to(root).parts)
        return p.is_file() and not p.name.endswith(".part") and not hidden

    paths = sorted(p for p in root.rglob("*") if keep(p))

    def row(p: Path) -> dict:
        rel, size = p.relative_to(root).as_posix(), p.stat().st_size
        if rel in old.index and old.at[rel, "size"] == size:
            return {"path": rel, **old.loc[rel].to_dict()}
        return {"path": rel, "size": size, "etag": "", "sha256": _hashes(p)[0]}

    with ThreadPoolExecutor(workers) as pool:
        rows = {r["path"]: r for r in pool.map(row, paths)}
    _write_manifest(rows, manifest)
    return pd.read_csv(manifest, dtype={"etag": str}, keep_default_na=False)[MANIFEST_COLUMNS]


def assign_splits(ids: pd.Series) -> pd.Series:
    """train, val, or test per tile in SPLIT_FRACTIONS, ordered by a seeded hash of the id.

    The tiles carry no location, so each tile is its own block in `block_splits`.
    """
    from orx.data.splits import block_splits

    index = pd.DataFrame({"aoi": "deepglobe", "tile_x": ids.astype(str), "tile_y": 0})
    return block_splits(index, SPLIT_SEED, SPLIT_FRACTIONS)


def prepare(force: bool = False) -> pd.DataFrame:
    """Resample train tiles to 0.6 m GSD and write images, masks, and manifest.csv."""
    root = out_dir()
    rows = []
    for id_, sat, mask in train_pairs(raw_dir()):
        img_out, mask_out = root / "images" / f"{id_}.tif", root / "masks" / f"{id_}.tif"
        if force or not (img_out.is_file() and mask_out.is_file()):
            img, raw = read_tif(sat), binarize(read_tif(mask))
            img_r, mask_r = resample_pair(img, raw, NATIVE_GSD, TARGET_GSD)
            write_tif(img_out, img_r)
            write_tif(mask_out, mask_r)
        rows.append({"id": id_, "image": f"images/{id_}.tif", "mask": f"masks/{id_}.tif"})
    table = pd.DataFrame(rows, columns=COLUMNS[:3])
    table["split"] = assign_splits(table["id"]).to_numpy()
    root.mkdir(parents=True, exist_ok=True)
    table.to_csv(root / "manifest.csv", index=False, lineterminator="\n")
    return table


def download(workers: int = 16, verify: bool = False, force: bool = False) -> pd.DataFrame:
    """Download DeepGlobe from Kaggle, hash the files, and resample the train tiles."""
    if force or len(train_pairs(raw_dir())) < N_TRAIN:
        if not has_credentials():
            raise RuntimeError(
                "Kaggle credentials not found. Create an API token at "
                "https://www.kaggle.com/settings and save it as ~/.kaggle/kaggle.json "
                "(%USERPROFILE%\\.kaggle\\kaggle.json on Windows), or set KAGGLE_API_TOKEN, "
                "or KAGGLE_USERNAME and KAGGLE_KEY."
            )
        import kagglehub

        raw_dir().mkdir(parents=True, exist_ok=True)
        # An incomplete raw_dir holds a partial archive or extraction from an interrupted run.
        # kagglehub refuses a non-empty output_dir unless forced, so the leftovers are replaced.
        leftover = any(raw_dir().iterdir())
        kagglehub.dataset_download(
            HANDLE, output_dir=str(raw_dir()), force_download=force or leftover
        )
    table = _write_hashes(workers, verify, force)
    prepare(force=force)
    return table
