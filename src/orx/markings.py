"""Track B models: a layered head (a sigmoid per layer) and a flat head (softmax over 6 classes).

The five layers are L0 surface, L1 line, L2 crossing, L3 stop, and L4 arrow
(`orx.data.nl_labels`). Label bands hold 0, 1, or 255 (no label). The flat target takes the
first positive layer in the order arrow, stop, line, crossing, surface. A pixel whose flat class
depends on a layer without a label is ignored. A flat prediction maps back to layers: every class
except background is surface, and each marking class is its own layer.

Losses: the layered head sums the masked BCE of each layer (weighted per layer), soft Dice, and
soft clDice on the line layer. The flat head sums cross entropy (weighted per class), soft Dice,
and soft clDice on the line class. Soft Dice is the same for both heads: per channel over the batch
for the five layers or the five classes other than background, averaged over the channels with
positives in the batch. Metrics are in `orx.layer_metrics`.

With `loss.partial: true`, the flat head learns from every labeled layer pixel (the post-hoc
control of H3a). Cross entropy becomes the marginal loss of Shi et al. (2021): the negative log of
the summed probabilities of the classes consistent with the known layers. Soft Dice and soft
clDice act on the layer probabilities of the flat head with the layer masks of the layered loss.
"""

from __future__ import annotations

import json
import logging
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import lightning as L
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf
from torch import nn
from torch.utils.data import DataLoader

from orx.layer_metrics import (
    FLAT_CLASSES,
    FLAT_ORDER,
    LAYERS,
    layer_tile_metrics,
    summarize_layers,
)
from orx.models.factory import build_model
from orx.train import RoadSegModule, run_dir

log = logging.getLogger(__name__)


def flat_target(t: torch.Tensor, ignore: int = 255) -> torch.Tensor:
    """(N, 5, H, W) layer labels to (N, H, W) flat classes with `ignore`."""
    cls = torch.zeros(t.shape[0], *t.shape[2:], dtype=torch.long, device=t.device)
    decided = torch.zeros_like(cls, dtype=torch.bool)
    unknown = torch.zeros_like(decided)
    for k, c in FLAT_ORDER:
        pos = (t[:, k] == 1) & ~decided & ~unknown
        cls[pos] = c
        decided |= pos
        unknown |= (t[:, k] == ignore) & ~decided
    cls[unknown] = ignore
    return cls


def flat_allowed(t: torch.Tensor, ignore: int = 255) -> torch.Tensor:
    """(N, 5, H, W) layer labels to (N, 6, H, W) booleans: the flat classes consistent with the
    known layers. A class is consistent when every layer before it in `FLAT_ORDER` is 0 or unknown
    and its own layer is 1 or unknown. Background is consistent when every layer is 0 or unknown.
    With every layer known, only the class of `flat_target` is consistent."""
    zero_or_unknown, one_or_unknown = (t == 0) | (t == ignore), (t == 1) | (t == ignore)
    shape = (t.shape[0], len(FLAT_CLASSES), *t.shape[2:])
    out = torch.zeros(shape, dtype=torch.bool, device=t.device)
    before = torch.ones_like(out[:, 0])
    for k, c in FLAT_ORDER:
        out[:, c] = before & one_or_unknown[:, k]
        before = before & zero_or_unknown[:, k]
    out[:, 0] = before
    return out


def soft_dice(p: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Soft Dice loss of masked (N, C, H, W) probabilities and targets, per channel over the batch
    with smoothing 1, averaged over the channels with positives."""
    inter, card = (p * t).sum((0, 2, 3)), (p + t).sum((0, 2, 3))
    has = t.sum((0, 2, 3)) > 0
    loss = 1 - (2 * inter + 1) / (card + 1)
    return loss[has].mean() if has.any() else p.sum() * 0


def flat_to_layers(cls: torch.Tensor) -> torch.Tensor:
    """(N, H, W) flat classes to (N, 5, H, W) boolean layers."""
    return torch.stack([cls >= 1] + [cls == c for c in (2, 3, 4, 5)], 1)


class LayerLoss(nn.Module):
    def __init__(self, bce_weights, dice=1.0, cldice=0.0, cldice_iters=10, ignore=255):
        super().__init__()
        # Not persistent: weights come from the config, also after `train.init_from`.
        w = torch.tensor(list(bce_weights), dtype=torch.float32)
        self.register_buffer("w", w, persistent=False)
        self.w_dice, self.w_cldice, self.ignore = dice, cldice, ignore
        if cldice > 0:
            from monai.losses import SoftclDiceLoss

            self.cldice = SoftclDiceLoss(iter_=cldice_iters)

    def forward(self, logits: torch.Tensor, target: torch.Tensor):
        logits = logits.float()
        valid = (target != self.ignore).float()
        t = (target == 1).float()
        bce = F.binary_cross_entropy_with_logits(logits, t, reduction="none") * valid
        bce_k = bce.sum((0, 2, 3)) / valid.sum((0, 2, 3)).clamp_min(1.0)
        p = torch.sigmoid(logits) * valid
        dice = soft_dice(p, t * valid)
        total = (self.w * bce_k).sum() + self.w_dice * dice
        parts = {"bce": bce_k.sum().detach(), "dice": dice.detach()}
        if self.w_cldice > 0:
            cl = self.cldice(p[:, 1:2], t[:, 1:2])
            total = total + self.w_cldice * cl
            parts["cldice"] = cl.detach()
        return total, parts


class FlatLoss(nn.Module):
    def __init__(
        self, class_weights, dice=1.0, cldice=0.0, cldice_iters=10, ignore=255, partial=False
    ):
        super().__init__()
        w = torch.tensor(list(class_weights), dtype=torch.float32)
        if partial and not bool((w == 1).all()):
            raise ValueError("the partial-label loss needs unit class weights")
        self.register_buffer("w", w, persistent=False)
        self.w_dice, self.w_cldice, self.ignore, self.partial = dice, cldice, ignore, partial
        if cldice > 0:
            from monai.losses import SoftclDiceLoss

            self.cldice = SoftclDiceLoss(iter_=cldice_iters)

    def partial_loss(self, logits: torch.Tensor, target: torch.Tensor):
        allowed = flat_allowed(target, self.ignore)
        informative = ~allowed.all(1)
        logp = torch.log_softmax(logits, 1)
        marg = torch.logsumexp(logp.masked_fill(~allowed, float("-inf")), 1)
        ce = -marg[informative].mean() if informative.any() else logits.sum() * 0
        valid = (target != self.ignore).float()
        t = (target == 1).float()
        q = logp.exp()
        p = torch.cat([1 - q[:, :1], q[:, 2:]], 1) * valid  # layer probabilities
        dice = soft_dice(p, t * valid)
        total = ce + self.w_dice * dice
        parts = {"ce": ce.detach(), "dice": dice.detach()}
        if self.w_cldice > 0:
            cl = self.cldice(p[:, 1:2], t[:, 1:2])
            total = total + self.w_cldice * cl
            parts["cldice"] = cl.detach()
        return total, parts

    def forward(self, logits: torch.Tensor, target: torch.Tensor):
        logits = logits.float()
        if self.partial:
            return self.partial_loss(logits, target)
        cls = flat_target(target, self.ignore)
        ce = F.cross_entropy(logits, cls, weight=self.w, ignore_index=self.ignore)
        valid = (cls != self.ignore).float().unsqueeze(1)
        p = torch.softmax(logits, 1)[:, 1:] * valid
        fg = torch.arange(1, logits.shape[1], device=cls.device).view(1, -1, 1, 1)
        t = (cls.unsqueeze(1) == fg).float() * valid
        dice = soft_dice(p, t)
        total = ce + self.w_dice * dice
        parts = {"ce": ce.detach(), "dice": dice.detach()}
        if self.w_cldice > 0:
            cl = self.cldice(p[:, 1:2], t[:, 1:2])
            total = total + self.w_cldice * cl
            parts["cldice"] = cl.detach()
        return total, parts


def predict_layers(logits: torch.Tensor, flat: bool, threshold: float = 0.5) -> torch.Tensor:
    """(N, 5, H, W) boolean layers from model logits."""
    if flat:
        return flat_to_layers(logits.argmax(1))
    return torch.sigmoid(logits.float()) > threshold


class LayerSegModule(RoadSegModule):
    """Lightning module of both Track B heads. `val/iou` is the mean IoU of the five layers."""

    def __init__(self, cfg: dict):
        L.LightningModule.__init__(self)
        self.save_hyperparameters({"cfg": cfg})
        self.cfg = OmegaConf.create(cfg)
        self.flat = self.cfg.task == "flat"
        expected = len(FLAT_CLASSES) if self.flat else len(LAYERS)
        if self.cfg.model.classes != expected:
            raise ValueError(f"task {self.cfg.task} needs model.classes={expected}")
        self.model = build_model(self.cfg.model)
        lo, ig = self.cfg.loss, self.cfg.data.ignore_index
        common = {
            "dice": lo.dice,
            "cldice": lo.get("cldice", 0.0),
            "cldice_iters": lo.get("cldice_iters", 10),
            "ignore": ig,
        }
        if self.flat:
            self.loss_fn = FlatLoss(lo.class_weights, partial=lo.get("partial", False), **common)
        else:
            self.loss_fn = LayerLoss(lo.layer_weights, **common)
        counts = torch.zeros(len(LAYERS), 3, dtype=torch.long)
        self.register_buffer("val_counts", counts, persistent=False)

    def validation_step(self, batch: dict, batch_idx: int) -> None:
        logits = self(batch["image"])
        loss, _ = self.loss_fn(logits, batch["mask"])
        self.log("val/loss", loss, prog_bar=True, batch_size=batch["image"].shape[0])
        pred = predict_layers(logits, self.flat, self.cfg.eval.threshold)
        t = batch["mask"]
        valid, g = t != self.cfg.data.ignore_index, t == 1
        p = pred & valid
        tp = (p & g).sum((0, 2, 3))
        fp = (p & ~g).sum((0, 2, 3))
        fn = (~p & g).sum((0, 2, 3))
        self.val_counts += torch.stack([tp, fp, fn], 1)

    def on_validation_epoch_end(self) -> None:
        tp, fp, fn = self.val_counts.float().unbind(1)
        iou = tp / (tp + fp + fn).clamp_min(1.0)
        for k, name in enumerate(LAYERS):
            self.log(f"val/iou_{name}", iou[k])
        self.log("val/iou", iou.mean(), prog_bar=True)
        self.val_counts.zero_()


def load_layer_module(run: Path, ckpt: str, device: torch.device) -> LayerSegModule:
    cfg = OmegaConf.load(run / "config.yaml")
    cfg.model.weights = None
    module = LayerSegModule.load_from_checkpoint(
        run / "checkpoints" / f"{ckpt}.ckpt",
        map_location="cpu",
        cfg=OmegaConf.to_container(cfg, resolve=True),
    )
    return module.eval().to(device)


def eval_settings(cfg: DictConfig) -> dict:
    return {
        "threshold": float(cfg.eval.threshold),
        "pad_multiple": int(cfg.eval.pad_multiple),
        "model_gsd_m": cfg.data.get("model_gsd_m"),
    }


def iter_predictions(
    run: Path, ckpt: str, ds, threshold: float, device: str | None = None, num_workers: int = 0
):
    """(id, predicted layers as a boolean array of layers x height x width) for every item of a
    layer dataset. A model trained at a coarser GSD (E-B4) sees the tile resampled as in
    training, and its logits are upsampled to the stored GSD."""
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    module = load_layer_module(run, ckpt, dev)
    loader = DataLoader(ds, batch_size=1, num_workers=num_workers)
    amp = dev.type == "cuda" and torch.cuda.is_bf16_supported()
    with torch.inference_mode():
        for batch in loader:
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
                logits = module(batch["image"].to(dev))
            h, w = int(batch["height"][0]), int(batch["width"][0])
            logits = logits[..., :h, :w].float()
            src = (int(batch["src_height"][0]), int(batch["src_width"][0]))
            if src != (h, w):
                logits = F.interpolate(logits, size=src, mode="bilinear", align_corners=False)
            yield batch["id"][0], predict_layers(logits, module.flat, threshold)[0].cpu().numpy()


def predict_target(
    cfg: DictConfig,
    seed: int,
    target: str,
    ids=None,
    ckpt: str = "best",
    device: str | None = None,
) -> dict[str, np.ndarray]:
    """Predicted layers of the tiles of an evaluation target, or of the tiles `ids` of it, with
    the threshold of the evaluation."""
    from orx.data.layer_dataset import model_scale, split_dataset
    from orx.evaluate import target_config

    data_cfg, split = target_config(cfg, target)
    ds = split_dataset(data_cfg, split, scale=model_scale(cfg))
    if ids is not None:
        keep = ds.rows["id"].astype(str).isin({str(i) for i in ids})
        ds.rows = ds.rows[keep].reset_index(drop=True)
    threshold, workers = eval_settings(cfg)["threshold"], int(data_cfg.eval.num_workers)
    return dict(iter_predictions(run_dir(cfg, seed), ckpt, ds, threshold, device, workers))


def evaluate_layers(
    cfg: DictConfig,
    seed: int,
    split: str = "test",
    ckpt: str = "best",
    force: bool = False,
    device: str | None = None,
    target: str | None = None,
    workers: int = 8,
    save_pred: bool = False,
) -> dict:
    """Evaluate a Track B run on `split` of its data or on `target`. Writes per-tile counts
    (`eval_<stem>_tiles.csv`) and the pooled summary (`eval_<stem>.json`). With `save_pred`, the
    predicted layers are kept as packed bits in `pred_<stem>.npz`. A data config with
    `fingerprint: true` adds the hash of its labels to the settings of the cached outputs."""
    from orx.data.layer_dataset import label_fingerprint, model_scale, split_dataset
    from orx.evaluate import target_config

    run = run_dir(cfg, seed)
    stem = f"{target or split}_{ckpt}"
    out_csv, out_json = run / f"eval_{stem}_tiles.csv", run / f"eval_{stem}.json"
    pred_path = run / f"pred_{stem}.npz"
    data_cfg = cfg
    if target is not None:
        data_cfg, split = target_config(cfg, target)
    s = eval_settings(cfg)
    if data_cfg.data.get("fingerprint"):
        s["labels"] = label_fingerprint(data_cfg, split)
    if out_json.is_file() and not force:
        cached = json.loads(out_json.read_text())
        if cached.get("settings") == s and (not save_pred or pred_path.is_file()):
            return cached
    ds = split_dataset(data_cfg, split, scale=model_scale(cfg))
    masks = dict(zip(ds.rows["id"].astype(str), ds.rows["mask"], strict=True))
    rows, pending, preds = [], [], {}
    with ProcessPoolExecutor(workers) as pool:
        nw = int(data_cfg.eval.num_workers)
        for tid, p in iter_predictions(run, ckpt, ds, s["threshold"], device, nw):
            packed = np.packbits(p)
            task = {"id": tid, "mask": str(ds.root / masks[tid]), "pred": packed, "shape": p.shape}
            pending.append(pool.submit(layer_tile_metrics, task))
            if save_pred:
                preds[tid] = packed
            if len(pending) >= 4 * workers:  # bound the predictions held in memory
                rows += [f.result() for f in pending[:workers]]
                pending = pending[workers:]
        rows += [f.result() for f in pending]
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False, lineterminator="\n")
    summary = {
        "name": cfg.name,
        "seed": seed,
        "target": target,
        "split": split,
        "ckpt": ckpt,
        "settings": s,
        **summarize_layers(df),
    }
    out_json.write_text(json.dumps(summary, indent=2))
    if save_pred:
        np.savez_compressed(pred_path, **{k.replace("/", "__"): v for k, v in preds.items()})
    return summary
