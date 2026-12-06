"""Tile datasets that read image and mask rasters listed in a manifest CSV.

Manifest columns: `id`, `image`, `mask`, `split`. Paths are relative to the data root.
Images are uint8 with at least 3 bands. Masks are uint8 with 0 background, 1 road, and
`ignore_index` for pixels without a label.
"""

from __future__ import annotations

import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import torch
from omegaconf import DictConfig
from rasterio.errors import NotGeoreferencedWarning
from torch.utils.data import Dataset, default_collate
from torchvision import tv_tensors
from torchvision.transforms import v2
from torchvision.transforms.v2 import functional as TF

from orx.config import data_root

# GDAL lists the whole directory on every open to look for sidecar files. On the exFAT data drive
# a folder of 6,226 tiles made each open take 255 ms. Tile rasters have no sidecar files.
READ_ENV = {"GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR"}


def read_raster(path: Path) -> np.ndarray:
    """Return a (bands, height, width) array."""
    with warnings.catch_warnings(), rasterio.Env(**READ_ENV):
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        with rasterio.open(path) as src:
            return src.read()


class RandomTranspose(v2.Transform):
    """Swap height and width (diagonal flip) with probability p."""

    def __init__(self, p: float = 0.5):
        super().__init__()
        self.p = p

    def make_params(self, flat_inputs: list) -> dict:
        return {"apply": bool(torch.rand(()) < self.p)}

    def transform(self, inpt, params: dict):
        if not params["apply"] or not isinstance(inpt, torch.Tensor):
            return inpt
        return tv_tensors.wrap(inpt.transpose(-1, -2), like=inpt)


def build_augment(cfg: DictConfig, ignore_index: int) -> v2.Transform:
    fill = {tv_tensors.Image: 0, tv_tensors.Mask: ignore_index}
    ops: list[v2.Transform] = []
    if cfg.hflip:
        ops.append(v2.RandomHorizontalFlip())
    if cfg.vflip:
        ops.append(v2.RandomVerticalFlip())
    if cfg.transpose:
        ops.append(RandomTranspose())
    a = cfg.affine
    if a.p > 0:
        affine = v2.RandomAffine(
            degrees=a.degrees, translate=(a.translate, a.translate), scale=tuple(a.scale), fill=fill
        )
        ops.append(v2.RandomApply([affine], p=a.p))
    c = cfg.color
    if c.p > 0:
        jitter = v2.ColorJitter(
            brightness=c.brightness,
            contrast=c.get("contrast", 0),
            saturation=c.saturation,
            hue=c.hue,
        )
        ops.append(v2.RandomApply([jitter], p=c.p))
    blur = cfg.get("blur")
    if blur and blur.p > 0:
        # The kernel spans 3 sigma on each side at the largest sigma. Masks pass unchanged.
        lo, hi = blur.sigma
        kernel = 2 * math.ceil(3 * hi) + 1
        ops.append(v2.RandomApply([v2.GaussianBlur(kernel, sigma=(lo, hi))], p=blur.p))
    return v2.Compose(ops)


class TileDataset(Dataset):
    """Random crops for training (`crop` set) or padded full tiles for evaluation (`crop` None)."""

    def __init__(
        self,
        rows: pd.DataFrame,
        root: Path,
        mean: list[float],
        std: list[float],
        crop: int | None = None,
        augment: v2.Transform | None = None,
        ignore_index: int = 255,
        pad_multiple: int = 32,
    ):
        self.rows = rows.reset_index(drop=True)
        self.root, self.mean, self.std = Path(root), list(mean), list(std)
        self.crop, self.augment = crop, augment
        self.ignore_index, self.pad_multiple = ignore_index, pad_multiple
        fill = {tv_tensors.Image: 0, tv_tensors.Mask: ignore_index}
        self.cropper = v2.RandomCrop(crop, pad_if_needed=True, fill=fill) if crop else None

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> dict:
        r = self.rows.iloc[i]
        img = tv_tensors.Image(torch.from_numpy(read_raster(self.root / r["image"])[:3]))
        mask = tv_tensors.Mask(torch.from_numpy(read_raster(self.root / r["mask"])[:1]))
        h, w = img.shape[-2:]
        if self.cropper is not None:
            img, mask = self.cropper(img, mask)
        else:
            ph = -h % self.pad_multiple
            pw = -w % self.pad_multiple
            if ph or pw:
                img = TF.pad(img, [0, 0, pw, ph], fill=0)
                mask = TF.pad(mask, [0, 0, pw, ph], fill=self.ignore_index)
        if self.augment is not None:
            img, mask = self.augment(img, mask)
        img = TF.normalize(TF.to_dtype(img, torch.float32, scale=True), self.mean, self.std)
        return {
            "image": img.as_subclass(torch.Tensor),
            "mask": mask.as_subclass(torch.Tensor),
            "id": str(r["id"]),
            "height": h,
            "width": w,
        }


def load_manifest(cfg: DictConfig) -> pd.DataFrame:
    """Read `data.manifest`, or build the Track A manifest when it is null."""
    if cfg.data.manifest is None:
        from orx.data.splits import track_a_manifest

        return track_a_manifest(cfg.data)
    return pd.read_csv(data_root(cfg) / cfg.data.manifest)


def pad_collate(batch: list[dict], ignore_index: int = 255) -> dict:
    """Stack evaluation tiles of different sizes. Images pad with 0, masks with `ignore_index`."""
    h = max(b["image"].shape[-2] for b in batch)
    w = max(b["image"].shape[-1] for b in batch)
    out = []
    for b in batch:
        ph, pw = h - b["image"].shape[-2], w - b["image"].shape[-1]
        out.append(
            b
            | {
                "image": torch.nn.functional.pad(b["image"], (0, pw, 0, ph), value=0.0),
                "mask": torch.nn.functional.pad(b["mask"], (0, pw, 0, ph), value=ignore_index),
            }
        )
    return default_collate(out)


def split_dataset(cfg: DictConfig, split: str, train: bool) -> TileDataset:
    rows = load_manifest(cfg)
    rows = rows[rows["split"] == split]
    if rows.empty:
        raise ValueError(f"manifest has no rows for split '{split}'")
    ignore = cfg.data.ignore_index
    return TileDataset(
        rows,
        data_root(cfg),
        mean=cfg.model.mean,
        std=cfg.model.std,
        crop=cfg.data.crop if train else None,
        augment=build_augment(cfg.augment, ignore) if train else None,
        ignore_index=ignore,
        pad_multiple=cfg.eval.pad_multiple,
    )
