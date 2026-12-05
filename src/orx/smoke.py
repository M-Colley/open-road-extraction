"""`orx smoke`: synthetic tiles, a short DLinkNet-34 run with a resume, and an evaluation.

The smoke run always starts fresh. The first `fit` stops after half the steps, the second
resumes from `last.ckpt`. The checks cover the resume, a falling training loss, and finite metrics.
"""

from __future__ import annotations

import json
import logging
import math
import time

import pandas as pd

from orx.config import load_config
from orx.data.synth_roads import make_dataset
from orx.evaluate import evaluate
from orx.paths import runs_dir
from orx.train import fit, run_dir

log = logging.getLogger(__name__)
METRICS = ("iou", "completeness", "correctness", "quality", "cldice")


def run_smoke(steps: int = 60, device: str = "cpu", seed: int = 0) -> dict:
    start = time.perf_counter()
    data = runs_dir() / "smoke" / "data"
    make_dataset(data, seed=seed)

    def cfg_for(max_steps: int):
        cfg = load_config("smoke", [f"train.max_steps={max_steps}", f"train.accelerator={device}"])
        cfg.data.root = str(data)
        return cfg

    fit(cfg_for(steps // 2), seed, force=True)
    cfg = cfg_for(steps)
    run = fit(cfg, seed)
    summary = evaluate(cfg, seed, split="test", force=True, device=device)

    logs = sorted((run / "logs").glob("version_*/metrics.csv"))
    metrics = pd.concat([pd.read_csv(p) for p in logs], ignore_index=True)
    loss = metrics.dropna(subset=["train/loss"]).sort_values("step")["train/loss"].to_numpy()
    done = json.loads((run / "done.json").read_text())
    checks = {
        "resumed_from_last_ckpt": len(logs) == 2,
        "reached_max_steps": done["global_step"] == steps,
        "checkpoints_written": all(
            (run / "checkpoints" / f).is_file() for f in ("best.ckpt", "last.ckpt")
        ),
        "train_loss_fell": bool(len(loss) >= 6 and loss[-3:].mean() < loss[:3].mean()),
        "metrics_finite": all(math.isfinite(summary[k]) for k in METRICS),
    }
    elapsed = time.perf_counter() - start
    checks["under_5_minutes"] = elapsed < 300
    return {
        "run_dir": str(run_dir(cfg, seed)),
        "elapsed_s": round(elapsed, 1),
        "first_train_loss": round(float(loss[0]), 4),
        "last_train_loss": round(float(loss[-1]), 4),
        "test": {k: round(summary[k], 4) for k in METRICS},
        "checks": checks,
        "passed": all(checks.values()),
    }
