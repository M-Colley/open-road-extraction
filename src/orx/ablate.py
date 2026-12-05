"""`orx ablate --matrix <name>`: train and evaluate every experiment and seed of a matrix file.

A matrix file in `configs/matrix/` lists `experiments` and `seeds`. Training runs seed by seed,
so the first seed of every experiment finishes first. Evaluation covers every target in each
experiment's `eval.targets`. Finished runs and evaluations are skipped, and an interrupted run
resumes from its last checkpoint. A failed run is logged and the batch continues.
"""

from __future__ import annotations

import gc
import logging
from pathlib import Path

import torch
from omegaconf import DictConfig, OmegaConf

from orx.config import load_config
from orx.paths import configs_dir

log = logging.getLogger(__name__)
STAGES = ("train", "eval")


def load_matrix(name: str | Path) -> DictConfig:
    path = Path(name)
    if not path.is_file():
        path = configs_dir() / "matrix" / f"{name}.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"matrix file not found: {name}")
    m = OmegaConf.load(path)
    if not m.get("name"):
        m.name = path.stem
    return m


def runs(m: DictConfig) -> list[tuple[str, int]]:
    """(experiment, seed) pairs, seed by seed."""
    return [(exp, int(seed)) for seed in m.seeds for exp in m.experiments]


def run(name: str | Path, stages=STAGES, device: str | None = None) -> list[str]:
    """Train and evaluate the matrix. Returns the failed steps, empty if all succeeded."""
    from orx.evaluate import evaluate
    from orx.train import fit

    m = load_matrix(name)
    failed = []
    if "train" in stages:
        for exp, seed in runs(m):
            try:
                fit(load_config(exp), seed)
            except Exception:
                log.exception("train failed: %s seed %d", exp, seed)
                failed.append(f"train {exp} seed {seed}")
            finally:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
    if "eval" in stages:
        for exp, seed in runs(m):
            cfg = load_config(exp)
            for target in cfg.eval.targets:
                try:
                    evaluate(cfg, seed, target=target, device=device)
                except Exception:
                    log.exception("eval failed: %s seed %d target %s", exp, seed, target)
                    failed.append(f"eval {exp} seed {seed} {target}")
    return failed
