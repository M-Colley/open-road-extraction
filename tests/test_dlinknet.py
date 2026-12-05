import pytest
import torch
from omegaconf import OmegaConf
from torch import nn

from orx.config import load_model_config
from orx.models.dlinknet import DLinkNet, bn_to_gn
from orx.models.factory import build_model, count_parameters


def _has(model: nn.Module, cls: type) -> bool:
    return any(isinstance(m, cls) for m in model.modules())


@pytest.mark.parametrize("size", [64, 128])
def test_output_shape(size):
    model = DLinkNet("resnet18", None, classes=1).eval()
    with torch.no_grad():
        out = model(torch.randn(2, 3, size, size))
    assert out.shape == (2, 1, size, size)


def test_multiclass_shape():
    model = DLinkNet("resnet18", None, classes=3).eval()
    with torch.no_grad():
        assert model(torch.randn(1, 3, 64, 64)).shape == (1, 3, 64, 64)


def test_norm_group_has_no_batchnorm():
    model = DLinkNet("resnet18", None, norm="group")
    assert not _has(model, nn.BatchNorm2d)
    assert _has(model, nn.GroupNorm)


def test_norm_batch_keeps_batchnorm():
    assert _has(DLinkNet("resnet18", None, norm="batch"), nn.BatchNorm2d)


def test_unknown_norm_raises():
    with pytest.raises(ValueError):
        DLinkNet("resnet18", None, norm="layer")


def test_bn_to_gn_copies_affine_and_groups():
    bn16, bn64 = nn.BatchNorm2d(16, eps=1e-3), nn.BatchNorm2d(64)
    for bn in (bn16, bn64):
        nn.init.normal_(bn.weight)
        nn.init.normal_(bn.bias)
    seq = bn_to_gn(nn.Sequential(bn16, nn.Sequential(bn64)), groups=32)
    gn16, gn64 = seq[0], seq[1][0]
    assert isinstance(gn16, nn.GroupNorm)
    assert gn16.num_groups == 16
    assert gn64.num_groups == 32
    assert gn16.eps == 1e-3
    assert torch.equal(gn16.weight, bn16.weight)
    assert torch.equal(gn16.bias, bn16.bias)
    assert torch.equal(gn64.weight, bn64.weight)


def test_dlinknet34_parameter_count():
    n = count_parameters(DLinkNet("resnet34", None))
    assert 30e6 < n < 32e6


def test_factory_dlinknet():
    cfg = load_model_config("dlinknet34")
    cfg.weights = None
    model = build_model(cfg)
    assert isinstance(model, DLinkNet)
    assert not _has(model, nn.BatchNorm2d)


def _unet_cfg(norm, **extra):
    return OmegaConf.merge(
        load_model_config("dlinknet34"),
        {"arch": "unet", "encoder": "resnet18", "weights": None, "norm": norm, **extra},
    )


@pytest.mark.parametrize("norm", ["batch", "group"])
def test_factory_smp_unet_with_kwargs(norm):
    model = build_model(_unet_cfg(norm, kwargs={"encoder_depth": 5})).eval()
    assert _has(model, nn.GroupNorm) == (norm == "group")
    with torch.no_grad():
        assert model(torch.randn(1, 3, 64, 64)).shape == (1, 1, 64, 64)


def test_factory_smp_unet_without_kwargs():
    model = build_model(_unet_cfg("group")).eval()
    with torch.no_grad():
        assert model(torch.randn(1, 3, 64, 64)).shape == (1, 1, 64, 64)
