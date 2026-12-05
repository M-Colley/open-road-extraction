"""Tile datasets that read image and mask rasters listed in a manifest CSV.

Manifest columns: `id`, `image`, `mask`, `split`. Paths are relative to the data root.
Images are uint8 with at least 3 bands. Masks are uint8 with 0 background, 1 road, and
`ignore_index` for pixels without a label.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import lightning as L
import numpy as np
import pandas as pd
import rasterio
import torch
from omegaconf import DictConfig
from rasterio.errors import NotGeoreferencedWarning
from torch.utils.data import DataLoader, Dataset, RandomSampler
from torchvision import tv_tensors
from torchvision.transforms import v2
from torchvision.transforms.v2 import functional as TF

from orx.config import data_root


def read_raster(path: Path) -> np.ndarray:
    """Return a (bands, height, width) array."""
    with warnings.catch_warnings():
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
        jitter = v2.ColorJitter(brightness=c.brightness, saturation=c.saturation, hue=c.hue)
        ops.append(v2.RandomApply([jitter], p=c.p))
    return v2.Compose(ops)


class TileDataset(Dataset):
    """Random crops for training (`crop` set) or full tiles padded to `pad_multiple` (`crop` None)."""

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
    return pd.read_csv(data_root(cfg) / cfg.data.manifest)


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


class TileDataModule(L.LightningDataModule):
    """One training epoch is `val_every_steps` optimizer steps of random crops drawn with replacement."""

    def __init__(self, cfg: DictConfig):
        super().__init__()
        self.cfg = cfg

    def setup(self, stage: str | None = None) -> None:
        self.train_ds = split_dataset(self.cfg, "train", train=True)
        self.val_ds = split_dataset(self.cfg, "val", train=False)

    def _loader(self, ds: Dataset, batch_size: int, sampler=None) -> DataLoader:
        workers = self.cfg.data.num_workers
        return DataLoader(
            ds,
            batch_size=batch_size,
            sampler=sampler,
            shuffle=False,
            num_workers=workers,
            persistent_workers=workers > 0,
            pin_memory=torch.cuda.is_available(),
            drop_last=sampler is not None,
        )

    def train_dataloader(self) -> DataLoader:
        t = self.cfg.train
        n = t.val_every_steps * t.grad_accum * t.batch_size
        sampler = RandomSampler(self.train_ds, replacement=True, num_samples=n)
        return self._loader(self.train_ds, t.batch_size, sampler)

    def val_dataloader(self) -> DataLoader:
        return self._loader(self.val_ds, self.cfg.eval.batch_size)
