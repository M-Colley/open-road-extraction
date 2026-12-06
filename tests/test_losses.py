import torch

from orx.losses import RoadLoss


def _batch(seed=0):
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(2, 1, 16, 16, generator=g)
    target = (torch.rand(2, 1, 16, 16, generator=g) > 0.7).float()
    target[:, :, :4, :] = 255
    return logits, target


def test_returns_finite_scalar_and_parts():
    loss, parts = RoadLoss()(*_batch())
    assert loss.ndim == 0
    assert torch.isfinite(loss)
    assert set(parts) == {"bce", "dice"}
    assert all(torch.isfinite(v) for v in parts.values())


def test_ignored_pixels_do_not_change_loss():
    logits, target = _batch()
    other = logits.clone()
    other[target == 255] += 100.0
    fn = RoadLoss()
    assert torch.allclose(fn(logits, target)[0], fn(other, target)[0], atol=1e-6)


def test_confident_correct_beats_confident_wrong():
    _, target = _batch()
    sign = torch.where(target == 1, 1.0, -1.0)
    fn = RoadLoss()
    good = fn(10 * sign, target)[0]
    bad = fn(-10 * sign, target)[0]
    assert good < bad


def test_gradients_reach_logits_and_ignored_get_zero():
    logits, target = _batch()
    logits.requires_grad_(True)
    RoadLoss()(logits, target)[0].backward()
    assert logits.grad is not None
    assert logits.grad.abs().sum() > 0
    assert torch.all(logits.grad[target == 255] == 0)


def test_cldice_part_and_total():
    logits, target = _batch()
    base, base_parts = RoadLoss()(logits, target)
    total, parts = RoadLoss(cldice=0.5)(logits, target)
    assert "cldice" not in base_parts
    assert set(parts) == {"bce", "dice", "cldice"}
    assert total >= base
    assert torch.isclose(total, base + 0.5 * parts["cldice"], atol=1e-6)


def test_cldice_ignores_ignored_pixels():
    logits, target = _batch()
    other = logits.clone()
    other[target == 255] += 100.0
    fn = RoadLoss(cldice=0.5)
    a, b = fn(logits, target)[1]["cldice"], fn(other, target)[1]["cldice"]
    assert torch.allclose(a, b, atol=1e-6)
