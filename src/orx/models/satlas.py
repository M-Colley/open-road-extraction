"""SatlasPretrain Swin-V2-B encoder (Bastani et al., 2023) with the smp U-Net decoder.

The weights are the NAIP aerial single-image RGB backbone of SatlasPretrain. They are released
under ODC-BY and hosted by TorchGeo on Hugging Face (`Swin_V2_B_Weights.NAIP_RGB_SI_SATLAS`). They
load into torchvision's `swin_v2_b` without missing or unexpected keys. The backbone expects RGB
scaled to [0, 1] without mean and std normalization.
"""

from __future__ import annotations

import re

import torch
import torchvision
from segmentation_models_pytorch.base import SegmentationHead
from segmentation_models_pytorch.base import initialization as init
from segmentation_models_pytorch.decoders.unet.decoder import UnetDecoder
from torch import nn
from torch.utils.checkpoint import checkpoint
from torchvision.ops import StochasticDepth

# Pinned to a Hugging Face revision. The file name ends in the first 8 hex digits of the file's
# SHA-256, which torch.hub checks.
SATLAS_NAIP_SI = (
    "https://hf.co/torchgeo/satlas/resolve/081d6607431bf36bdb59c223777cbb267131b8f2/"
    "aerial_swinb_si-e4169eb1.pth"
)
WEIGHTS = {"satlas_naip_si": SATLAS_NAIP_SI}
STAGES = (1, 3, 5, 7)  # indices of the four Swin stages in `features`; 2, 4, 6 merge patches


class SwinV2Encoder(nn.Module):
    """torchvision Swin-V2-B stages in the smp encoder layout.

    The outputs are the input, an empty map at stride 2, and the four stages at strides 4 to 32,
    as smp's timm encoder returns them for encoders without a stride 2 stage.
    """

    out_channels = (3, 0, 128, 256, 512, 1024)
    output_stride = 32

    def __init__(self, weights: str | None = None, stochastic_depth: float = 0.0):
        super().__init__()
        swin = torchvision.models.swin_v2_b()
        # torchvision fixes the stochastic depth of Swin-V2-B at 0.5 for ImageNet training.
        for m in swin.modules():
            if isinstance(m, StochasticDepth):
                m.p = stochastic_depth
        self.grad_checkpointing = False
        if weights:
            url = WEIGHTS.get(weights, weights)
            state = torch.hub.load_state_dict_from_url(url, map_location="cpu", check_hash=True)
            swin.load_state_dict(state)
        self.features = swin.features

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        n, _, h, w = x.shape
        out = [x, x.new_empty(n, 0, h // 2, w // 2)]
        y = x
        for i, layer in enumerate(self.features):
            if self.grad_checkpointing and i in STAGES and torch.is_grad_enabled():
                for block in layer:
                    y = checkpoint(block, y, use_reentrant=False)
            else:
                y = layer(y)
            if i in STAGES:
                out.append(y.permute(0, 3, 1, 2))  # channels last to channels first
        return out

    def set_grad_checkpointing(self, enable: bool = True) -> None:
        """Recompute the activations of each Swin block in the backward pass."""
        self.grad_checkpointing = enable

    def layer_id(self, name: str) -> int:
        """Depth index for layer-wise rate decay: 0 for the patch embedding, then one per block.

        Patch merging layers share the index of the first block of the following stage.
        """
        m = re.match(r"features\.(\d+)\.(?:(\d+)\.)?", name)
        if m is None:
            raise ValueError(f"unexpected parameter name: {name}")
        index, block = int(m.group(1)), m.group(2)
        if index == 0:
            return 0
        before = sum(len(self.features[s]) for s in STAGES if s < index)
        if index in STAGES:
            return before + int(block) + 1
        return before + 1

    @property
    def num_layers(self) -> int:
        return sum(len(self.features[s]) for s in STAGES) + 1


class SatlasSwinUnet(nn.Module):
    """U-Net with the SatlasPretrain Swin-V2-B encoder. Input sides must be multiples of 32."""

    def __init__(
        self,
        weights: str | None = "satlas_naip_si",
        classes: int = 1,
        decoder_channels: tuple[int, ...] = (256, 128, 64, 32, 16),
    ):
        super().__init__()
        self.encoder = SwinV2Encoder(weights)
        self.decoder = UnetDecoder(
            encoder_channels=self.encoder.out_channels,
            decoder_channels=decoder_channels,
            n_blocks=len(decoder_channels),
        )
        self.segmentation_head = SegmentationHead(decoder_channels[-1], classes, kernel_size=3)
        init.initialize_decoder(self.decoder)
        init.initialize_head(self.segmentation_head)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.segmentation_head(self.decoder(self.encoder(x)))
