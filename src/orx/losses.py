"""Training losses. Pixels equal to `ignore_index` carry no loss."""

from __future__ import annotations

import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F
from torch import nn


class RoadLoss(nn.Module):
    """Weighted sum of masked BCE and batch-level soft Dice (D-LinkNet recipe), computed in fp32.

    A positive `cldice` weight adds MONAI's soft clDice (Shit et al., 2021) with `cldice_iters`
    soft skeleton iterations. Ignored pixels are 0 in its prediction and target.
    """

    def __init__(
        self,
        bce: float = 1.0,
        dice: float = 1.0,
        ignore_index: int = 255,
        cldice: float = 0.0,
        cldice_iters: int = 10,
    ):
        super().__init__()
        self.w_bce, self.w_dice, self.ignore_index = bce, dice, ignore_index
        self.dice = smp.losses.DiceLoss(mode="binary", from_logits=True, ignore_index=ignore_index)
        self.w_cldice = cldice
        if cldice > 0:
            from monai.losses import SoftclDiceLoss

            self.cldice = SoftclDiceLoss(iter_=cldice_iters)

    def forward(
        self, logits: torch.Tensor, target: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        logits, target = logits.float(), target.float()
        valid = (target != self.ignore_index).float()
        bce = F.binary_cross_entropy_with_logits(logits, target * valid, reduction="none")
        bce = (bce * valid).sum() / valid.sum().clamp_min(1.0)
        dice = self.dice(logits, target)
        total = self.w_bce * bce + self.w_dice * dice
        parts = {"bce": bce.detach(), "dice": dice.detach()}
        if self.w_cldice > 0:
            cldice = self.cldice(torch.sigmoid(logits) * valid, target * valid)
            total = total + self.w_cldice * cldice
            parts["cldice"] = cldice.detach()
        return total, parts
