"""Evaluation of a trained run on one split: per-tile counts (CSV) and a pooled summary (JSON).

Inference is a single pass on the full tile, padded to a multiple of 32, without TTA.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd
import torch
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

from orx.data.dataset import split_dataset
from orx.metrics import summarize, tile_counts
from orx.train import RoadSegModule, run_dir

log = logging.getLogger(__name__)


def load_module(run: Path, ckpt: str, device: torch.device) -> RoadSegModule:
    cfg = OmegaConf.load(run / "config.yaml")
    cfg.model.weights = None  # the checkpoint holds all weights
    module = RoadSegModule.load_from_checkpoint(
        run / "checkpoints" / f"{ckpt}.ckpt",
        map_location=device,
        cfg=OmegaConf.to_container(cfg, resolve=True),
    )
    return module.eval().to(device)


@torch.inference_mode()
def evaluate(
    cfg: DictConfig,
    seed: int,
    split: str = "test",
    ckpt: str = "best",
    force: bool = False,
    device: str | None = None,
) -> dict:
    run = run_dir(cfg, seed)
    out_csv = run / f"eval_{split}_{ckpt}_tiles.csv"
    out_json = run / f"eval_{split}_{ckpt}.json"
    if out_json.exists() and not force:
        log.info("skip: %s exists", out_json)
        return json.loads(out_json.read_text())

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    module = load_module(run, ckpt, dev)
    ds = split_dataset(cfg, split, train=False)
    loader = DataLoader(ds, batch_size=cfg.eval.batch_size, num_workers=cfg.data.num_workers)
    amp = dev.type == "cuda" and torch.cuda.is_bf16_supported()
    tol_px = cfg.eval.relaxed_tol_m / cfg.data.gsd_m
    thr, ignore = cfg.eval.threshold, cfg.data.ignore_index

    rows = []
    for batch in loader:
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
            logits = module(batch["image"].to(dev))
        probs = torch.sigmoid(logits.float())[:, 0].cpu().numpy()
        masks = batch["mask"][:, 0].numpy()
        for i, tile_id in enumerate(batch["id"]):
            h, w = int(batch["height"][i]), int(batch["width"][i])
            m = masks[i, :h, :w]
            counts = tile_counts(probs[i, :h, :w] > thr, m == 1, tol_px, valid=m != ignore)
            rows.append({"id": tile_id, **counts})

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    summary = {"name": cfg.name, "seed": seed, "split": split, "ckpt": ckpt, **summarize(df)}
    out_json.write_text(json.dumps(summary, indent=2))
    return summary
