"""Training with Lightning. Runs live in `runs/<name>/seed<k>` and are cached and resumable.

A run with `done.json` is skipped. A run without it resumes from `checkpoints/last.ckpt`.
Raising `train.max_steps` extends a finished run. Any other config change needs `--force`.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import shutil
import sys
import time
from pathlib import Path

import lightning as L
import torch
from lightning.pytorch.callbacks import EMAWeightAveraging, LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from lightning.pytorch.plugins.io import TorchCheckpointIO
from omegaconf import DictConfig, OmegaConf
from torchmetrics.classification import BinaryJaccardIndex

from orx.config import config_hash
from orx.data.datamodule import TileDataModule
from orx.data.dataset import load_manifest
from orx.envinfo import limit_cuda_memory, provenance
from orx.losses import RoadLoss
from orx.models.factory import build_model
from orx.optim import param_groups
from orx.paths import runs_dir

log = logging.getLogger(__name__)


class LocalCheckpointIO(TorchCheckpointIO):
    """Write each checkpoint to a temporary file beside its target, then rename it.

    Lightning stages checkpoints in the system temp directory. That fails when the system drive is
    full and copies every checkpoint across drives when the runs directory is elsewhere.
    """

    def save_checkpoint(self, checkpoint: dict, path, storage_options=None) -> None:
        if storage_options is not None:
            raise TypeError("storage_options is not supported")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        torch.save(checkpoint, tmp)
        tmp.replace(path)


class RoadSegModule(L.LightningModule):
    def __init__(self, cfg: dict):
        super().__init__()
        self.save_hyperparameters({"cfg": cfg})
        self.cfg = OmegaConf.create(cfg)
        self.model = build_model(self.cfg.model)
        ignore = self.cfg.data.ignore_index
        loss = self.cfg.loss
        self.loss_fn = RoadLoss(
            loss.bce,
            loss.dice,
            ignore,
            cldice=loss.get("cldice", 0.0),
            cldice_iters=loss.get("cldice_iters", 10),
        )
        self.val_iou = BinaryJaccardIndex(threshold=self.cfg.eval.threshold, ignore_index=ignore)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def training_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        loss, parts = self.loss_fn(self(batch["image"]), batch["mask"])
        bs = batch["image"].shape[0]
        self.log("train/loss", loss, prog_bar=True, batch_size=bs)
        self.log_dict({f"train/{k}": v for k, v in parts.items()}, batch_size=bs)
        return loss

    def validation_step(self, batch: dict, batch_idx: int) -> None:
        logits = self(batch["image"])
        loss, _ = self.loss_fn(logits, batch["mask"])
        bs = batch["image"].shape[0]
        self.log("val/loss", loss, prog_bar=True, batch_size=bs)
        self.val_iou.update(torch.sigmoid(logits.float()), batch["mask"].long())
        self.log("val/iou", self.val_iou, prog_bar=True, batch_size=bs)

    def configure_optimizers(self):
        o, m = self.cfg.optim, self.cfg.model
        params = param_groups(
            self.model,
            o.lr,
            o.weight_decay,
            encoder_lr_mult=m.get("encoder_lr_mult", 1.0),
            layer_decay=m.get("layer_decay"),
        )
        optimizers = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}
        opt = optimizers[o.name](params, lr=o.lr, weight_decay=o.weight_decay)
        sched = torch.optim.lr_scheduler
        if o.schedule == "plateau":
            plateau = sched.ReduceLROnPlateau(
                opt, mode="min", factor=o.plateau_factor, patience=o.plateau_patience
            )
            return {
                "optimizer": opt,
                "lr_scheduler": {"scheduler": plateau, "monitor": "val/loss", "interval": "epoch"},
            }
        if o.schedule == "cosine":
            warm, total = o.warmup_steps, self.cfg.train.max_steps
            cosine = sched.SequentialLR(
                opt,
                [
                    sched.LinearLR(opt, start_factor=1e-3, total_iters=warm),
                    sched.CosineAnnealingLR(opt, T_max=max(1, total - warm)),
                ],
                milestones=[warm],
            )
            return {"optimizer": opt, "lr_scheduler": {"scheduler": cosine, "interval": "step"}}
        if o.schedule == "none":
            return opt
        raise ValueError(f"unknown schedule: {o.schedule}")


def run_dir(cfg: DictConfig, seed: int) -> Path:
    return runs_dir() / cfg.name / f"seed{seed}"


def resolve_precision(precision: str, accelerator: str) -> str:
    if precision != "auto":
        return precision
    gpu = accelerator in ("auto", "gpu", "cuda") and torch.cuda.is_available()
    return "bf16-mixed" if gpu and torch.cuda.is_bf16_supported() else "32-true"


def finished(cfg: DictConfig, seed: int) -> bool:
    """Whether the run has trained to `train.max_steps`. A run of another config raises."""
    run = run_dir(cfg, seed)
    meta, done = run / "run.json", run / "done.json"
    if meta.exists() and json.loads(meta.read_text())["config_hash"] != config_hash(cfg):
        raise RuntimeError(f"{run} holds a run with a different config. Use --force to retrain.")
    return done.exists() and json.loads(done.read_text())["max_steps"] >= cfg.train.max_steps


def fit(cfg: DictConfig, seed: int, force: bool = False) -> Path:
    run = run_dir(cfg, seed)
    if force and run.exists():
        shutil.rmtree(run)
    if finished(cfg, seed):
        log.info("skip: %s is complete", run)
        return run
    h = config_hash(cfg)
    meta_path, done_path = run / "run.json", run / "done.json"
    old = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    if cfg.get("pseudo"):
        # M5: train on the targets built from the teacher run with the same seed. The config hash
        # above covers the teacher and the settings, and the manifest covers the label paths.
        from orx.data.pseudo import pseudo_labels

        cfg = copy.deepcopy(cfg)
        cfg.data.label_train = pseudo_labels(cfg, seed)
    # The manifest is part of the run's identity: chips.csv or a manifest file can change.
    task = cfg.get("task")  # Track B: layers or flat
    if task:
        from orx.data.layer_dataset import manifest_table

        table = manifest_table(cfg)
    else:
        table = load_manifest(cfg)
    manifest = table.to_csv(index=False, lineterminator="\n")
    m_hash = hashlib.sha256(manifest.encode()).hexdigest()[:16]
    if old.get("manifest_hash", m_hash) != m_hash:
        raise RuntimeError(f"{run} used a different manifest. Use --force to retrain.")

    run.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, run / "config.yaml")
    (run / "manifest.csv").write_text(manifest, encoding="utf-8", newline="\n")
    meta = {
        "name": cfg.name,
        "seed": seed,
        "config_hash": h,
        "manifest_hash": m_hash,
        **provenance(),
    }
    meta_path.write_text(json.dumps(meta, indent=2))

    L.seed_everything(seed, workers=True)
    torch.set_float32_matmul_precision("high")
    t = cfg.train
    limit_cuda_memory(t.cuda_mem_fraction)
    precision = resolve_precision(t.precision, t.accelerator)
    ckpt_dir = run / "checkpoints"
    best = ModelCheckpoint(
        dirpath=ckpt_dir,
        filename="best",
        monitor="val/iou",
        mode="max",
        save_top_k=1,
        auto_insert_metric_name=False,
        enable_version_counter=False,
    )
    # Lightning 2.6 writes save_last only when a top-k file is saved, so a run whose val/iou
    # stops improving would resume from an old state. This unmonitored callback overwrites
    # last.ckpt after every validation.
    latest = ModelCheckpoint(
        dirpath=ckpt_dir, filename="last", save_top_k=1, enable_version_counter=False
    )
    callbacks = [best, latest, LearningRateMonitor(logging_interval="step")]
    if t.get("ema_decay"):
        # The average serves validation and fills the checkpoint `state_dict`, so evaluation
        # loads it. The current weights stay in the checkpoint for resuming.
        callbacks.append(EMAWeightAveraging(decay=t.ema_decay))
    progress = t.progress_bar if t.progress_bar is not None else sys.stderr.isatty()
    trainer = L.Trainer(
        accelerator=t.accelerator,
        devices=t.devices,
        precision=precision,
        max_steps=t.max_steps,
        max_epochs=-1,
        accumulate_grad_batches=t.grad_accum,
        logger=CSVLogger(run, name="logs"),
        callbacks=callbacks,
        plugins=[LocalCheckpointIO()],
        log_every_n_steps=t.log_every_steps,
        num_sanity_val_steps=0,
        benchmark=torch.cuda.is_available(),
        enable_progress_bar=progress,
        enable_model_summary=False,
        default_root_dir=run,
    )
    container = OmegaConf.to_container(cfg, resolve=True)
    if task:
        from orx.data.datamodule import LayerDataModule
        from orx.markings import LayerSegModule

        module, data = LayerSegModule(container), LayerDataModule(cfg)
    else:
        module, data = RoadSegModule(container), TileDataModule(cfg)
    last = ckpt_dir / "last.ckpt"
    init = t.get("init_from")
    if init and not last.exists():
        # Fine-tuning (E-A5): start from the weights of another run with the same seed. With EMA,
        # its `state_dict` holds the average, the weights that its evaluation used.
        src = (
            runs_dir()
            / init.exp
            / f"seed{seed}"
            / "checkpoints"
            / f"{init.get('ckpt', 'best')}.ckpt"
        )
        module.load_state_dict(
            torch.load(src, map_location="cpu", weights_only=False)["state_dict"]
        )
        log.info("initialized from %s", src)
    start = time.perf_counter()
    trainer.fit(module, datamodule=data, ckpt_path=last if last.exists() else None)
    done = {
        "max_steps": t.max_steps,
        "global_step": trainer.global_step,
        "best_val_iou": float(best.best_model_score) if best.best_model_score is not None else None,
        "precision": precision,
        "wall_s_last_session": round(time.perf_counter() - start, 1),
    }
    done_path.write_text(json.dumps(done, indent=2))
    return run
