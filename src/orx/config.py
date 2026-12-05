"""Experiment configuration.

Merge order: `configs/defaults.yaml`, then `configs/data/<data_config>.yaml` into `data`, then
`configs/model/<model_config>.yaml` into `model`, then the experiment file, then CLI overrides
in OmegaConf dotlist form (for example `train.max_steps=100`).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

from orx.paths import configs_dir, data_dir


def resolve_exp_path(exp: str | Path) -> Path:
    path = Path(exp)
    if path.is_file():
        return path.resolve()
    candidate = configs_dir() / "exp" / f"{exp}.yaml"
    if candidate.is_file():
        return candidate
    raise FileNotFoundError(f"experiment config not found: {exp}")


def load_config(exp: str | Path, overrides: list[str] | None = None) -> DictConfig:
    exp_path = resolve_exp_path(exp)
    exp_cfg = OmegaConf.load(exp_path)
    cfg = OmegaConf.load(configs_dir() / "defaults.yaml")
    for section, key in (("data", "data_config"), ("model", "model_config")):
        name = exp_cfg.get(key)
        if name:
            part = OmegaConf.load(configs_dir() / section / f"{name}.yaml")
            cfg = OmegaConf.merge(cfg, {section: part})
    cfg = OmegaConf.merge(cfg, exp_cfg)
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(list(overrides)))
    if not cfg.get("name"):
        cfg.name = exp_path.stem
    validate(cfg)
    return cfg


def load_data_config(name: str, overrides: list[str] | None = None) -> DictConfig:
    """Data defaults merged with `configs/data/<name>.yaml` and `data.*` dotlist overrides."""
    cfg = OmegaConf.load(configs_dir() / "defaults.yaml")
    cfg = OmegaConf.merge(cfg, {"data": OmegaConf.load(configs_dir() / "data" / f"{name}.yaml")})
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(list(overrides)))
    return cfg.data


def load_model_config(name: str) -> DictConfig:
    """Model defaults merged with `configs/model/<name>.yaml`."""
    base = OmegaConf.load(configs_dir() / "defaults.yaml").model
    return OmegaConf.merge(base, OmegaConf.load(configs_dir() / "model" / f"{name}.yaml"))


def validate(cfg: DictConfig) -> None:
    t = cfg.train
    if t.max_steps % t.val_every_steps != 0:
        raise ValueError("train.max_steps must be a multiple of train.val_every_steps")


def data_root(cfg: DictConfig) -> Path:
    root = Path(cfg.data.root) if cfg.data.root else data_dir()
    return root if root.is_absolute() else data_dir() / root


def config_hash(cfg: DictConfig, exclude: tuple[str, ...] = ("train.max_steps",)) -> str:
    """Hash of the resolved config without keys that may change when a run is extended."""
    container = OmegaConf.to_container(cfg, resolve=True)
    for dotted in exclude:
        node = container
        *parents, leaf = dotted.split(".")
        for p in parents:
            node = node.get(p, {})
        node.pop(leaf, None)
    blob = json.dumps(container, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:16]
