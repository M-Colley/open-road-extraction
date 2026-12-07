"""Lightning data module for training. Kept apart from `orx.data.dataset`, because DataLoader
workers on Windows import the dataset module, and importing Lightning takes about 10 s.
"""

from __future__ import annotations

from functools import partial

import lightning as L
import torch
from omegaconf import DictConfig
from torch.utils.data import DataLoader, Dataset, RandomSampler

from orx.data import layer_dataset
from orx.data.dataset import pad_collate, split_dataset


class TileDataModule(L.LightningDataModule):
    """One epoch is `val_every_steps` optimizer steps of random crops drawn with replacement."""

    def __init__(self, cfg: DictConfig):
        super().__init__()
        self.cfg = cfg

    def setup(self, stage: str | None = None) -> None:
        self.train_ds = split_dataset(self.cfg, "train", train=True)
        self.val_ds = split_dataset(self.cfg, "val", train=False)

    def _loader(self, ds: Dataset, batch_size: int, sampler=None) -> DataLoader:
        # Each worker process on Windows commits about 1.8 GB for the torch CUDA libraries.
        workers = self.cfg.data.num_workers if sampler is not None else self.cfg.eval.num_workers
        return DataLoader(
            ds,
            batch_size=batch_size,
            sampler=sampler,
            shuffle=False,
            num_workers=workers,
            persistent_workers=workers > 0,
            pin_memory=torch.cuda.is_available(),
            drop_last=sampler is not None,
            collate_fn=None
            if sampler is not None
            else partial(pad_collate, ignore_index=ds.ignore_index),
        )

    def train_dataloader(self) -> DataLoader:
        t = self.cfg.train
        n = t.val_every_steps * t.grad_accum * t.batch_size
        sampler = RandomSampler(self.train_ds, replacement=True, num_samples=n)
        return self._loader(self.train_ds, t.batch_size, sampler)

    def val_dataloader(self) -> DataLoader:
        return self._loader(self.val_ds, self.cfg.eval.batch_size)


class LayerDataModule(TileDataModule):
    """Track B: layer stacks from one or more training sources and the real validation blocks.

    Without `data.mix`, crops come uniformly from the pooled sources. With it, every batch holds
    `data.mix[i]` crops of source i.
    """

    def setup(self, stage: str | None = None) -> None:
        self.train_ds = layer_dataset.train_dataset(self.cfg)
        self.val_ds = layer_dataset.split_dataset(self.cfg, "val")

    def train_dataloader(self) -> DataLoader:
        mix = self.cfg.data.get("mix")
        if not mix:
            return super().train_dataloader()
        t = self.cfg.train
        parts = self.train_ds.datasets
        if len(mix) != len(parts) or sum(mix) != t.batch_size:
            raise ValueError("data.mix needs one count per source that sum to train.batch_size")
        sampler = layer_dataset.MixedBatchSampler(
            [len(d) for d in parts], list(mix), t.val_every_steps * t.grad_accum
        )
        workers = self.cfg.data.num_workers
        return DataLoader(
            self.train_ds,
            batch_sampler=sampler,
            num_workers=workers,
            persistent_workers=workers > 0,
            pin_memory=torch.cuda.is_available(),
        )
