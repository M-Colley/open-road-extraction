"""DLinkNet (Zhou et al., 2018) with the GroupNorm change of Bonafilia et al. (2019).

Written from the D-LinkNet paper: a ResNet encoder, a center block of cascaded dilated 3x3
convolutions whose outputs are summed with the input, and a LinkNet decoder with transposed
convolutions. The encoder comes from segmentation-models-pytorch.
"""

from __future__ import annotations

import math

import segmentation_models_pytorch as smp
import torch
from torch import nn


def bn_to_gn(module: nn.Module, groups: int = 32) -> nn.Module:
    """Replace every BatchNorm2d with GroupNorm and copy the BN affine parameters.

    The group count is gcd(groups, channels). Layers with fewer than `groups` channels stay valid.
    """
    for name, child in module.named_children():
        if isinstance(child, nn.BatchNorm2d):
            c = child.num_features
            gn = nn.GroupNorm(math.gcd(groups, c), c, eps=child.eps, affine=True)
            if child.affine:
                with torch.no_grad():
                    gn.weight.copy_(child.weight)
                    gn.bias.copy_(child.bias)
            setattr(module, name, gn)
        else:
            bn_to_gn(child, groups)
    return module


class DilatedCenter(nn.Module):
    """Cascaded dilated 3x3 convolutions. The block returns the input plus every branch output."""

    def __init__(self, channels: int, dilations: tuple[int, ...] = (1, 2, 4, 8)):
        super().__init__()
        self.convs = nn.ModuleList(
            nn.Conv2d(channels, channels, 3, padding=d, dilation=d) for d in dilations
        )
        for conv in self.convs:
            nn.init.zeros_(conv.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, h = x, x
        for conv in self.convs:
            h = torch.relu(conv(h))
            out = out + h
        return out


class LinkNetDecoderBlock(nn.Sequential):
    """1x1 reduction to in/4 channels, 3x3 transposed convolution with stride 2, 1x1 expansion."""

    def __init__(self, in_channels: int, out_channels: int):
        mid = in_channels // 4
        super().__init__(
            nn.Conv2d(in_channels, mid, 1),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(mid, mid, 3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, out_channels, 1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )


class DLinkNet(nn.Module):
    """DLinkNet that returns logits at input resolution. Input sides must be multiples of 32."""

    def __init__(
        self,
        encoder_name: str = "resnet34",
        encoder_weights: str | None = "imagenet",
        in_channels: int = 3,
        classes: int = 1,
        dilations: tuple[int, ...] = (1, 2, 4, 8),
        norm: str = "group",
        gn_groups: int = 32,
    ):
        super().__init__()
        self.encoder = smp.encoders.get_encoder(
            encoder_name, in_channels=in_channels, depth=5, weights=encoder_weights
        )
        ch = self.encoder.out_channels  # (in, stem, stride 4, 8, 16, 32)
        self.center = DilatedCenter(ch[5], dilations)
        self.decoder4 = LinkNetDecoderBlock(ch[5], ch[4])
        self.decoder3 = LinkNetDecoderBlock(ch[4], ch[3])
        self.decoder2 = LinkNetDecoderBlock(ch[3], ch[2])
        self.decoder1 = LinkNetDecoderBlock(ch[2], ch[2])
        self.head = nn.Sequential(
            nn.ConvTranspose2d(ch[2], 32, 4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, classes, 3, padding=1),
        )
        if norm == "group":
            bn_to_gn(self, gn_groups)
        elif norm != "batch":
            raise ValueError(f"unknown norm: {norm}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.encoder(x)
        e1, e2, e3, e4 = f[2], f[3], f[4], self.center(f[5])
        d4 = self.decoder4(e4) + e3
        d3 = self.decoder3(d4) + e2
        d2 = self.decoder2(d3) + e1
        d1 = self.decoder1(d2)
        return self.head(d1)
