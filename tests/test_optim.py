"""Unit tests of orx.optim parameter groups and the warmup and cosine schedule of RoadSegModule."""

from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf
from torch import nn

from orx.optim import encoder_layer_ids, no_weight_decay, param_groups
from orx.train import RoadSegModule


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(2, 2)


class Vit(nn.Module):
    """Mimics a timm ViT: blocks, a final norm, embeddings."""

    def __init__(self, n=3):
        super().__init__()
        self.cls_token = nn.Parameter(torch.zeros(1, 1, 2))
        self.pos_embed = nn.Parameter(torch.zeros(1, 2, 2))
        self.blocks = nn.ModuleList(Block() for _ in range(n))
        self.norm = nn.LayerNorm(2)


class VitEncoder(nn.Module):
    """smp-style wrapper: the timm model sits under `.model`."""

    def __init__(self, n=3):
        super().__init__()
        self.model = Vit(n)


class Net(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Linear(2, 1)


class CustomEncoder(nn.Module):
    num_layers = 4

    def __init__(self):
        super().__init__()
        self.stem = nn.Linear(2, 2)
        self.deep = nn.Linear(2, 2)

    @staticmethod
    def layer_id(name: str) -> int:
        return 0 if name.startswith("stem") else 3


def by_param(groups):
    return {id(p): (g["lr"], g["weight_decay"]) for g in groups for p in g["params"]}


def test_no_weight_decay_rule():
    assert no_weight_decay("encoder.blocks.0.fc.bias", nn.Parameter(torch.zeros(2)))
    assert no_weight_decay("encoder.cls_token", nn.Parameter(torch.zeros(1, 1, 2)))
    assert no_weight_decay("encoder.pos_embed", nn.Parameter(torch.zeros(1, 2, 2)))
    assert not no_weight_decay("encoder.blocks.0.fc.weight", nn.Parameter(torch.zeros(2, 2)))


def test_default_returns_flat_list():
    net = Net(CustomEncoder())
    assert param_groups(net, 1e-3) == list(net.parameters())


def test_frozen_parameters_are_skipped():
    net = Net(CustomEncoder())
    net.head.weight.requires_grad_(False)
    out = param_groups(net, 1e-3)
    assert len(out) == len(list(net.parameters())) - 1
    assert all(p is not net.head.weight for p in out)


def test_weight_decay_splits_biases_and_weights():
    net = Net(CustomEncoder())
    info = by_param(param_groups(net, 1e-3, weight_decay=0.05))
    weights = (net.encoder.stem.weight, net.encoder.deep.weight, net.head.weight)
    biases = (net.encoder.stem.bias, net.encoder.deep.bias, net.head.bias)
    assert all(info[id(p)] == (1e-3, 0.05) for p in weights)
    assert all(info[id(p)] == (1e-3, 0.0) for p in biases)


def test_encoder_lr_mult_scales_only_encoder():
    net = Net(CustomEncoder())
    info = by_param(param_groups(net, 1e-3, encoder_lr_mult=0.1))
    for p in net.encoder.parameters():
        assert info[id(p)][0] == pytest.approx(1e-4)
    for p in net.head.parameters():
        assert info[id(p)][0] == 1e-3


def test_encoder_lr_mult_without_encoder_attribute():
    groups = param_groups(nn.Linear(2, 1), 1e-3, weight_decay=0.1, encoder_lr_mult=0.1)
    assert {(g["lr"], g["weight_decay"]) for g in groups} == {(1e-3, 0.1), (1e-3, 0.0)}


def test_layer_decay_custom_encoder():
    net = Net(CustomEncoder())
    info = by_param(param_groups(net, 1.0, encoder_lr_mult=0.5, layer_decay=0.5))
    # top = num_layers - 1 = 3: stem is layer 0 (0.5 * 0.5**3), deep is layer 3 (0.5)
    assert info[id(net.encoder.stem.weight)][0] == pytest.approx(0.5 * 0.5**3)
    assert info[id(net.encoder.deep.weight)][0] == pytest.approx(0.5)
    assert info[id(net.head.weight)][0] == 1.0


def test_vit_layer_ids():
    layer_id, top = encoder_layer_ids(VitEncoder(3))
    assert top == 4  # embeddings 0, blocks 1..3, final norm 4
    assert layer_id("model.cls_token") == 0
    assert layer_id("model.pos_embed") == 0
    assert layer_id("model.blocks.0.fc.weight") == 1
    assert layer_id("model.blocks.2.fc.weight") == 3
    assert layer_id("model.norm.weight") == 4
    assert layer_id("model.fc_norm.bias") == 4
    assert layer_id("model.head.weight") == 4


def test_layer_decay_vit_rates_and_no_decay():
    net = Net(VitEncoder(3))
    info = by_param(param_groups(net, 1.0, weight_decay=0.1, layer_decay=0.5))
    enc = net.encoder.model
    assert info[id(enc.cls_token)] == (pytest.approx(0.5**4), 0.0)
    assert info[id(enc.blocks[0].fc.weight)] == (pytest.approx(0.5**3), 0.1)
    assert info[id(enc.blocks[0].fc.bias)] == (pytest.approx(0.5**3), 0.0)
    assert info[id(enc.blocks[2].fc.weight)] == (pytest.approx(0.5), 0.1)
    assert info[id(enc.norm.weight)] == (1.0, 0.0)
    assert info[id(net.head.weight)] == (1.0, 0.1)


def test_layer_decay_errors():
    with pytest.raises(ValueError, match="encoder"):
        param_groups(nn.Linear(2, 1), 1e-3, layer_decay=0.9)
    with pytest.raises(ValueError, match="layer decay is not defined"):
        param_groups(Net(nn.Linear(2, 2)), 1e-3, layer_decay=0.9)


def module(schedule, **optim):
    cfg = OmegaConf.create(
        {
            "optim": {
                "name": "adam",
                "lr": 1.0,
                "weight_decay": 0.0,
                "schedule": schedule,
                "warmup_steps": 4,
                "plateau_factor": 0.5,
                "plateau_patience": 2,
                **optim,
            },
            "model": {},
            "train": {"max_steps": 14},
        }
    )
    return SimpleNamespace(cfg=cfg, model=nn.Linear(2, 1))


def test_cosine_schedule_warmup_then_cosine():
    out = RoadSegModule.configure_optimizers(module("cosine"))
    opt, sched = out["optimizer"], out["lr_scheduler"]["scheduler"]
    assert out["lr_scheduler"]["interval"] == "step"
    lrs = []
    for _ in range(15):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    assert lrs[0] == pytest.approx(1e-3)  # start_factor
    assert lrs[1] == pytest.approx(1e-3 + (1 - 1e-3) * 1 / 4)
    assert lrs[3] == pytest.approx(1e-3 + (1 - 1e-3) * 3 / 4)
    assert lrs[4] == pytest.approx(1.0)  # warmup ends at the base rate
    assert lrs[9] == pytest.approx(0.5, abs=1e-6)  # cosine over 10 steps, halfway
    assert lrs[14] == pytest.approx(0.0, abs=1e-6)


def test_plateau_schedule():
    out = RoadSegModule.configure_optimizers(module("plateau"))
    cfg = out["lr_scheduler"]
    assert cfg["monitor"] == "val/loss" and cfg["interval"] == "epoch"
    for _ in range(4):  # one best epoch, then three without improvement: patience 2 exceeded
        cfg["scheduler"].step(1.0)
    assert out["optimizer"].param_groups[0]["lr"] == pytest.approx(0.5)


def test_no_schedule_returns_optimizer_and_adamw():
    opt = RoadSegModule.configure_optimizers(module("none", name="adamw", weight_decay=0.1))
    assert isinstance(opt, torch.optim.AdamW)
    assert {g["weight_decay"] for g in opt.param_groups} == {0.1, 0.0}


def test_unknown_schedule_raises():
    with pytest.raises(ValueError, match="unknown schedule"):
        RoadSegModule.configure_optimizers(module("step"))
