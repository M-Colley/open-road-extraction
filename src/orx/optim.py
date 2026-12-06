"""Optimizer parameter groups.

`model.encoder_lr_mult` scales the learning rate of the encoder. `model.layer_decay` adds
layer-wise rate decay to a transformer encoder: the parameters of depth index i train at
`layer_decay ** (top - i)` times the encoder rate. Biases, norm parameters, and token
embeddings never take weight decay. With the defaults (multiplier 1, no layer decay, no weight
decay) the result is one flat parameter list.
"""

from __future__ import annotations

import re
from collections.abc import Callable

from torch import nn

NO_DECAY_NAMES = ("cls_token", "reg_token", "pos_embed", "mask_token")


def _vit_layer_ids(encoder: nn.Module) -> tuple[Callable[[str], int], int]:
    """Depth index of a timm ViT inside smp's encoder: 0 for embeddings, block i is i + 1."""
    n = len(encoder.model.blocks)

    def layer_id(name: str) -> int:
        m = re.search(r"(?:^|\.)blocks\.(\d+)\.", name)
        if m:
            return int(m.group(1)) + 1
        return n + 1 if re.search(r"(?:^|\.)(?:norm|fc_norm|head)\.", name) else 0

    return layer_id, n + 1


def encoder_layer_ids(encoder: nn.Module) -> tuple[Callable[[str], int], int]:
    """The depth index function and the top index of an encoder that supports layer decay."""
    if hasattr(encoder, "layer_id"):
        return encoder.layer_id, encoder.num_layers - 1
    if hasattr(getattr(encoder, "model", None), "blocks"):
        return _vit_layer_ids(encoder)
    raise ValueError(f"layer decay is not defined for {type(encoder).__name__}")


def no_weight_decay(name: str, param: nn.Parameter) -> bool:
    return param.ndim <= 1 or name.split(".")[-1] in NO_DECAY_NAMES


def param_groups(
    model: nn.Module,
    lr: float,
    weight_decay: float = 0.0,
    encoder_lr_mult: float = 1.0,
    layer_decay: float | None = None,
) -> list:
    """Parameters grouped by learning rate and weight decay, for any torch optimizer."""
    params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    if encoder_lr_mult == 1.0 and layer_decay is None and weight_decay == 0.0:
        return [p for _, p in params]
    encoder = getattr(model, "encoder", None)
    if layer_decay is not None:
        if encoder is None:
            raise ValueError("layer decay needs a model with an `encoder` attribute")
        layer_id, top = encoder_layer_ids(encoder)
    groups: dict[tuple[float, float], list] = {}
    for name, p in params:
        rate = lr
        if encoder is not None and name.startswith("encoder."):
            rate *= encoder_lr_mult
            if layer_decay is not None:
                rate *= layer_decay ** (top - layer_id(name.removeprefix("encoder.")))
        wd = 0.0 if no_weight_decay(name, p) else weight_decay
        groups.setdefault((rate, wd), []).append(p)
    return [{"params": ps, "lr": r, "weight_decay": wd} for (r, wd), ps in groups.items()]
