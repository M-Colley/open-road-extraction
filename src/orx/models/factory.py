"""Build a segmentation model from a model config.

`arch: dlinknet` builds DLinkNet. `arch: satlas_unet` builds the SatlasPretrain Swin-V2-B
U-Net. Any other `arch` goes to `smp.create_model` (for example `unet`, `upernet`, `dpt`) with
`encoder`, `weights`, and the optional `kwargs` mapping. `norm: group` converts every
BatchNorm2d to GroupNorm.
"""

from __future__ import annotations

import segmentation_models_pytorch as smp
from omegaconf import DictConfig, OmegaConf
from torch import nn

from orx.models.dlinknet import DLinkNet, bn_to_gn


def build_model(cfg: DictConfig) -> nn.Module:
    arch = cfg.arch.lower()
    weights = cfg.get("weights")
    in_channels = cfg.get("in_channels", 3)
    if arch == "satlas_unet":
        from orx.models.satlas import SatlasSwinUnet

        if in_channels != 3:
            raise ValueError("the Satlas encoder takes 3 bands")
        model = SatlasSwinUnet(weights=weights, classes=cfg.classes)
        if cfg.get("norm") == "group":
            bn_to_gn(model, cfg.get("gn_groups", 32))
        if cfg.get("grad_checkpointing"):
            model.encoder.set_grad_checkpointing(True)
        return model
    if arch == "dlinknet":
        return DLinkNet(
            encoder_name=cfg.encoder,
            encoder_weights=weights,
            in_channels=in_channels,
            classes=cfg.classes,
            dilations=tuple(cfg.get("dilations", (1, 2, 4, 8))),
            norm=cfg.get("norm", "group"),
            gn_groups=cfg.get("gn_groups", 32),
        )
    extra = cfg.get("kwargs")
    kwargs = OmegaConf.to_container(extra, resolve=True) if extra else {}
    model = smp.create_model(
        arch,
        encoder_name=cfg.encoder,
        encoder_weights=weights,
        in_channels=in_channels,
        classes=cfg.classes,
        **kwargs,
    )
    if cfg.get("norm") == "group":
        bn_to_gn(model, cfg.get("gn_groups", 32))
    if cfg.get("grad_checkpointing"):
        # Recompute encoder activations in the backward pass to save memory (timm encoders).
        model.encoder.model.set_grad_checkpointing(True)
    return model


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
