"""Evaluation of a trained run: per-tile counts (CSV) and a pooled summary (JSON).

Inference is a single pass on the full tile, padded to a multiple of 32, without TTA. A run is
evaluated on a split of its own data, or on a target from `eval.targets`. A target names a data
config, a split, optional `data.*` overrides, and an optional batch size. Outputs are cached in
the run directory: `eval_<split>_<ckpt>` for the run's own data, `eval_<target>_<ckpt>` for a
target.
"""

from __future__ import annotations

import copy
import json
import logging
from functools import partial
from pathlib import Path

import pandas as pd
import torch
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

from orx.config import load_data_config
from orx.data.dataset import pad_collate, split_dataset
from orx.metrics import summarize, tile_counts
from orx.train import RoadSegModule, run_dir

log = logging.getLogger(__name__)


def load_module(run: Path, ckpt: str, device: torch.device) -> RoadSegModule:
    cfg = OmegaConf.load(run / "config.yaml")
    cfg.model.weights = None  # the checkpoint holds all weights
    # Load on the CPU: the checkpoint also holds the optimizer state, which the GPU does not need.
    module = RoadSegModule.load_from_checkpoint(
        run / "checkpoints" / f"{ckpt}.ckpt",
        map_location="cpu",
        cfg=OmegaConf.to_container(cfg, resolve=True),
    )
    return module.eval().to(device)


def target_config(cfg: DictConfig, target: str) -> tuple[DictConfig, str]:
    """The run config with the data of `eval.targets[target]`, and the target's split."""
    if target not in cfg.eval.targets:
        raise KeyError(f"{cfg.name} has no eval target {target!r}")
    t = cfg.eval.targets[target]
    out = copy.deepcopy(cfg)
    out.data = load_data_config(t.data, list(t.get("overrides") or []))
    out.eval.batch_size = t.get("batch_size") or cfg.eval.batch_size
    return out, t.split


@torch.inference_mode()
def evaluate(
    cfg: DictConfig,
    seed: int,
    split: str = "test",
    ckpt: str = "best",
    force: bool = False,
    device: str | None = None,
    target: str | None = None,
) -> dict:
    """Evaluate on `split` of the run's own data, or on `target` (which sets its own split)."""
    run = run_dir(cfg, seed)
    stem = f"eval_{target or split}_{ckpt}"
    out_csv, out_json = run / f"{stem}_tiles.csv", run / f"{stem}.json"
    if out_json.exists() and not force:
        log.info("skip: %s exists", out_json)
        return json.loads(out_json.read_text())

    data_cfg = cfg
    if target is not None:
        data_cfg, split = target_config(cfg, target)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    module = load_module(run, ckpt, dev)
    ds = split_dataset(data_cfg, split, train=False)
    loader = DataLoader(
        ds,
        batch_size=data_cfg.eval.batch_size,
        num_workers=data_cfg.eval.num_workers,
        collate_fn=partial(pad_collate, ignore_index=ds.ignore_index),
    )
    amp = dev.type == "cuda" and torch.cuda.is_bf16_supported()
    tol_px = data_cfg.eval.relaxed_tol_m / data_cfg.data.gsd_m
    thr, ignore = data_cfg.eval.threshold, data_cfg.data.ignore_index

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
    df.to_csv(out_csv, index=False, lineterminator="\n")
    summary = {
        "name": cfg.name,
        "seed": seed,
        "target": target,
        "split": split,
        "ckpt": ckpt,
        **summarize(df),
    }
    out_json.write_text(json.dumps(summary, indent=2))
    return summary
