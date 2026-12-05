# Model card

No trained weights exist yet. This card lists the planned models, the pretrained weights they start from, and the licensing rules for released weights.

## Planned models and pretrained weights

| Model | Pretrained weights | Source | License |
|---|---|---|---|
| B0: DLinkNet-34 with GroupNorm | ImageNet ResNet-34 | torchvision through segmentation-models-pytorch | BSD-3 code; ImageNet terms apply to the data; flag for legal review before commercial release |
| M1: ConvNeXt-T with UNet or UPerNet | ImageNet | timm | Apache-2.0; same ImageNet note |
| M1: SatlasPretrain Swin-V2-B | NAIP aerial | torchgeo | To verify |
| M1: DINOv3 ViT-L/16 with DPT head | SAT-493M (Maxar imagery) | `timm/vit_large_patch16_dinov3.sat493m` on Hugging Face | DINOv3 License; gated; needs the user's acceptance |
| M1 fallback: DINOv2 ViT-B | LVD-142M | timm or transformers | Apache-2.0 |
| Track B zero-shot baseline: SAM 3 | Meta release | Hugging Face | SAM License; gated; needs the user's acceptance |

## Rules for released weights

1. The default released weights are trained only on commercially usable data.
2. Weights trained on Massachusetts, SkyScapes, or Argoverse 2 inherit the research or non-commercial restriction of that data. They are not released as defaults. Weights trained on DeepGlobe are never released, because the DeepGlobe license agreements expired on 2019-07-31 (`docs/data_card.md`, section "DeepGlobe roads").
3. Weights derived from DINOv3 carry the DINOv3 License.
4. The license status of weights trained on CC BY-SA imagery and ODbL labels needs legal review before release.
