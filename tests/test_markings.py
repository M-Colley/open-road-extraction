"""Tests for orx.markings: flat targets, both losses, predictions, and the validation counts."""

import pytest
import torch
from torch import nn

from orx import markings as mk
from orx.config import load_config

CLASS_W = [0.1, 0.1, 0.5, 10.0, 10.0, 10.0]
LAYER_W = [0.1, 0.1, 1.0, 10.0, 1.6]


def labels(n=2, size=32, seed=0):
    g = torch.Generator().manual_seed(seed)
    t = torch.randint(0, 2, (n, 5, size, size), generator=g, dtype=torch.uint8)
    t[:, 0, :4] = 1
    t[:, 1, 8:12, 4:28] = 1
    t[:, 2, 14:20, 14:20] = 1
    t[:, 3, 24:26] = 255
    return t


def test_flat_target_precedence_and_ignore():
    t = torch.zeros(1, 5, 1, 4, dtype=torch.uint8)
    t[:, 0] = 1
    t[:, 2, :, 1:] = 1
    t[:, 1, :, 2:] = 1
    t[:, 4, :, 3] = 1
    assert mk.flat_target(t)[0, 0].tolist() == [1, 3, 2, 5]
    t[:, 3, :, 0] = 255
    assert mk.flat_target(t)[0, 0, 0] == 255


def test_flat_to_layers():
    cls = torch.tensor([[[0, 1, 2, 3, 4, 5]]])
    lay = mk.flat_to_layers(cls)
    assert lay.shape == (1, 5, 1, 6) and lay.dtype == torch.bool
    assert lay[0, 0, 0].tolist() == [False, True, True, True, True, True]
    for k in range(1, 5):
        assert lay[0, k, 0].tolist() == [c == k + 1 for c in range(6)]


def test_predict_layers_both_heads():
    logits = torch.randn(2, 5, 8, 8)
    p = mk.predict_layers(logits, flat=False)
    assert p.dtype == torch.bool and torch.equal(p, logits > 0)
    assert mk.predict_layers(logits, flat=False, threshold=0.9).sum() < p.sum()
    flat_logits = torch.randn(2, 6, 8, 8)
    p = mk.predict_layers(flat_logits, flat=True)
    assert p.shape == (2, 5, 8, 8)
    assert torch.equal(p, mk.flat_to_layers(flat_logits.argmax(1)))
    assert not (p[:, 1:].sum(1) > 1).any()  # marking classes are exclusive


@pytest.mark.parametrize("cldice", [0.0, 0.5])
def test_layer_loss(cldice):
    loss_fn = mk.LayerLoss(LAYER_W, dice=1.0, cldice=cldice)
    t = labels()
    logits = torch.randn(2, 5, 32, 32, requires_grad=True)
    loss, parts = loss_fn(logits, t)
    assert torch.isfinite(loss) and ("cldice" in parts) == (cldice > 0)
    loss.backward()
    assert torch.isfinite(logits.grad).all() and logits.grad.abs().sum() > 0
    # Changing logits at ignored pixels leaves the loss unchanged.
    other = logits.detach().clone()
    other[t == 255] += 5.0
    assert torch.allclose(loss_fn(other, t)[0].detach(), loss.detach(), atol=1e-5)
    assert (logits.grad[t == 255] == 0).all()


def test_layer_loss_without_positives_is_finite():
    t = torch.zeros(1, 5, 16, 16, dtype=torch.uint8)
    loss, _ = mk.LayerLoss(LAYER_W)(torch.randn(1, 5, 16, 16, requires_grad=True), t)
    assert torch.isfinite(loss)


@pytest.mark.parametrize("cldice", [0.0, 0.5])
def test_flat_loss(cldice):
    loss_fn = mk.FlatLoss(CLASS_W, dice=1.0, cldice=cldice)
    t = labels()
    logits = torch.randn(2, 6, 32, 32, requires_grad=True)
    loss, parts = loss_fn(logits, t)
    assert torch.isfinite(loss) and ("cldice" in parts) == (cldice > 0)
    loss.backward()
    assert torch.isfinite(logits.grad).all() and logits.grad.abs().sum() > 0
    cls = mk.flat_target(t)
    other = logits.detach().permute(0, 2, 3, 1).clone()
    other[cls == 255] += 5.0
    other = other.permute(0, 3, 1, 2).contiguous()
    assert (cls == 255).any()
    assert torch.allclose(loss_fn(other, t)[0].detach(), loss.detach(), atol=1e-5)
    assert (logits.grad.permute(0, 2, 3, 1)[cls == 255] == 0).all()


def tiny_cfg(task="layers", classes=5, **kw):
    over = [f"task={task}", f"model.classes={classes}", "model.encoder=resnet18"]
    over += ["model.weights=null", "data.sampling.class_uniform=0"] + [
        f"{k}={v}" for k, v in kw.items()
    ]
    return load_config("b_layers_real", over)


def test_module_rejects_wrong_classes():
    from omegaconf import OmegaConf

    for task, classes in (("layers", 6), ("flat", 5), ("layers", 3)):
        cfg = tiny_cfg(task, classes)
        with pytest.raises(ValueError, match=r"model.classes"):
            mk.LayerSegModule(OmegaConf.to_container(cfg, resolve=True))


class Fixed(nn.Module):
    """Returns preset logits whatever the input."""

    def __init__(self, logits):
        super().__init__()
        self.logits = logits

    def forward(self, x):
        return self.logits


@pytest.mark.filterwarnings("ignore:You are trying")
def test_validation_counts_and_reset():
    from omegaconf import OmegaConf

    cfg = OmegaConf.to_container(tiny_cfg(), resolve=True)
    module = mk.LayerSegModule(cfg)
    t = torch.zeros(1, 5, 4, 4, dtype=torch.uint8)
    t[:, 0, :2] = 1  # surface: 8 positives
    t[:, 0, 3] = 255  # one row unlabelled
    logits = torch.full((1, 5, 4, 4), -5.0)
    logits[:, 0, :1] = 5.0  # predicts 4 positive pixels, all true
    logits[:, 0, 2:] = 5.0  # 4 false positives on row 2, row 3 unlabelled
    module.model = Fixed(logits)
    module.validation_step({"image": torch.zeros(1, 3, 4, 4), "mask": t}, 0)
    tp, fp, fn = module.val_counts[0].tolist()
    assert (tp, fp, fn) == (4, 4, 4)
    assert module.val_counts[1:].sum() == 0
    module.on_validation_epoch_end()
    assert module.val_counts.sum() == 0


def test_soft_dice():
    t = torch.zeros(2, 3, 8, 8)
    t[:, 0, :4] = 1
    t[:, 2, 4:, :4] = 1  # channel 1 has no positives
    assert mk.soft_dice(t.clone(), t).item() == pytest.approx(0.0, abs=1e-6)
    p = t.clone()
    p[:, 1] = 1.0  # a prediction on a channel without positives is not penalised
    assert mk.soft_dice(p, t).item() == pytest.approx(0.0, abs=1e-6)
    p[:, 0] = 0.0  # channel 0 missed entirely: (1 - 1 / (64 + 1)); channel 2 perfect
    want = ((1 - 1 / 65) + 0.0) / 2
    assert mk.soft_dice(p, t).item() == pytest.approx(want, abs=1e-5)
    zero = mk.soft_dice(torch.rand(1, 2, 4, 4, requires_grad=True), torch.zeros(1, 2, 4, 4))
    assert zero.item() == 0.0


def test_flat_and_layer_dice_agree_without_overlap():
    g = torch.Generator().manual_seed(1)
    cls = torch.randint(1, 6, (2, 24, 24), generator=g)
    cls[:, :4] = 0
    t = torch.zeros(2, 5, 24, 24, dtype=torch.uint8)
    for k in range(5):
        t[:, k] = cls == k + 1  # disjoint layers: flat class k + 1 is layer k
    flat_logits = torch.randn(2, 6, 24, 24, generator=g)
    p = torch.softmax(flat_logits, 1)[:, 1:].clamp(1e-6, 1 - 1e-6)
    layer_logits = torch.log(p / (1 - p))
    _, flat_parts = mk.FlatLoss(CLASS_W, dice=1.0)(flat_logits, t)
    _, layer_parts = mk.LayerLoss(LAYER_W, dice=1.0)(layer_logits, t)
    assert flat_parts["dice"].item() == pytest.approx(layer_parts["dice"].item(), abs=1e-4)


UNIT_W = [1, 1, 1, 1, 1, 1]


def known_labels(seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 2, (2, 5, 32, 32), generator=g, dtype=torch.uint8)


def test_flat_allowed_matches_flat_target_with_known_layers():
    t = known_labels(1)
    allowed = mk.flat_allowed(t)
    assert (allowed.sum(1) == 1).all()
    assert torch.equal(allowed.float().argmax(1), mk.flat_target(t))


def test_flat_allowed_with_unknown_markings():
    t = torch.full((1, 5, 2, 2), 255, dtype=torch.uint8)
    t[:, 0, 0] = 1  # carriageway: any class but background
    t[:, 0, 1] = 0  # other ground: background or a marking class
    a = mk.flat_allowed(t)[0]
    assert a[:, 0, 0].tolist() == [False, True, True, True, True, True]
    assert a[:, 1, 0].tolist() == [True, False, True, True, True, True]
    assert mk.flat_allowed(torch.full((1, 5, 1, 1), 255, dtype=torch.uint8)).all()


@pytest.mark.parametrize("cldice", [0.0, 0.5])
def test_partial_flat_loss_equals_cross_entropy_with_known_layers(cldice):
    t, logits = known_labels(2), torch.randn(2, 6, 32, 32)
    _, full = mk.FlatLoss(UNIT_W, cldice=cldice)(logits, t)
    _, part = mk.FlatLoss(UNIT_W, cldice=cldice, partial=True)(logits, t)
    assert torch.allclose(part["ce"], full["ce"], atol=1e-5)
    assert ("cldice" in part) == (cldice > 0)


def test_partial_flat_loss_learns_surface_under_unknown_markings():
    t = torch.full((1, 5, 8, 8), 255, dtype=torch.uint8)
    t[:, 0] = 1
    logits = torch.zeros(1, 6, 8, 8, requires_grad=True)
    loss, parts = mk.FlatLoss(UNIT_W, partial=True)(logits, t)
    assert torch.isfinite(loss) and parts["ce"] > 0
    loss.backward()
    assert (logits.grad[:, 0] > 0).all()  # more background raises the loss
    assert (logits.grad[:, 1:] < 0).all()


def test_partial_flat_loss_needs_unit_weights_and_reaches_module():
    from omegaconf import OmegaConf

    with pytest.raises(ValueError, match="unit class weights"):
        mk.FlatLoss(CLASS_W, partial=True)
    cfg = tiny_cfg("flat", 6, **{"loss.partial": "true"})
    assert mk.LayerSegModule(OmegaConf.to_container(cfg, resolve=True)).loss_fn.partial
