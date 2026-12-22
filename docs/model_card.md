# Model card

Phase 2, Phase 3, and Phase 5 runs have trained weights. None are released yet. This card lists the models, the pretrained weights they start from, and the licensing rules for released weights.

## Models and pretrained weights

| Model | Pretrained weights | Source | License |
|---|---|---|---|
| B0: DLinkNet-34 with GroupNorm | ImageNet ResNet-34 | torchvision through segmentation-models-pytorch | BSD-3 code; ImageNet terms apply to the data; flag for legal review before commercial release |
| B0 with BatchNorm (E-A2 fidelity check) | ImageNet ResNet-34 | torchvision through segmentation-models-pytorch | As B0 |
| M1 candidate: ConvNeXt-T with U-Net | ImageNet-1k (`convnext_tiny.fb_in1k`) | `timm/convnext_tiny.fb_in1k` on Hugging Face, revision b43a6303c9fc at download | Apache-2.0 (Hugging Face card); same ImageNet note |
| M1 candidate: SatlasPretrain Swin-V2-B with U-Net | NAIP aerial RGB, single image (`aerial_swinb_si`) | `torchgeo/satlas` on Hugging Face, revision 081d6607 (pinned in `orx.models.satlas`) | ODC-BY (SatlasPretrain release). The Hugging Face card of `torchgeo/satlas` states Apache-2.0. ODC-BY governs, because it is the more restrictive of the two |
| M1 candidate: DINOv2 ViT-B/14 with DPT head | LVD-142M | `timm/vit_base_patch14_dinov2.lvd142m` on Hugging Face, revision 4685c99dabff at download | Apache-2.0 |
| M1 candidate: DINOv3 ViT-L/16 with DPT head | SAT-493M (Maxar imagery) | `timm/vit_large_patch16_dinov3.sat493m` on Hugging Face, revision ce148bd5ed3d at download | DINOv3 License; gated; accepted by the user |
| Track B layered and flat heads: U-Net with GroupNorm | ImageNet ResNet-34 | torchvision through segmentation-models-pytorch | As B0. The training data are PDOK imagery (CC BY 4.0), BGT and GDR labels (CC0 1.0), and synthetic scenes on PDOK backgrounds, all commercially usable |
| Track B zero-shot baseline (E-B5): SAM 3, inference only | Meta release (Carion et al., 2025) | `facebook/sam3` on Hugging Face, revision 3c879f39826c, through transformers | SAM License; gated; the user applied, and access was granted on 2026-12-10. The license grants use, reproduction, distribution, and derivative works, with trade-control conditions. A publication of research results that use SAM 3 must acknowledge the SAM Materials (section 1.b.ii) |

## Rules for released weights

1. The default released weights are trained only on commercially usable data.
2. Weights trained on Massachusetts, SkyScapes, or Argoverse 2 inherit the research or non-commercial restriction of that data. They are not released as defaults. Weights trained on DeepGlobe are never released, because the DeepGlobe license agreements expired on 2019-07-31 (`docs/data_card.md`, section "DeepGlobe roads").
3. Weights derived from DINOv3 carry the DINOv3 License.
4. E-B5 trains no weights. The masks of its zero-shot model enter no label and no released file. The repository keeps only their metrics, and `docs/report.md` acknowledges the use of the model as its license requires.
5. The license status of weights trained on CC BY-SA imagery and ODbL labels needs legal review before release.
6. Released Track A weights come with the tuned threshold of their run (`threshold_val_best.json`). The mean tuned threshold of an arm lies between 0.22 and 0.88, so 0.5 does not suit every model (`docs/report.md`, Appendix A.14).

## Release classes

The rules above sort the trained weights into four classes. No weights are released yet.

| Runs | Training data | Release |
|---|---|---|
| Track B heads (`b_layers_*`, `b_flat_*`) | PDOK imagery (CC BY 4.0), BGT and GDR labels (CC0 1.0), and synthetic scenes on PDOK backgrounds | Default release. The attribution "Beeldmateriaal Nederland" applies, and so does the ImageNet note of B0 |
| Track A runs on SpaceNet (`e_a1_osm_*`, `p3_*` except `p3_b0_dinov3`) | SpaceNet imagery and human labels (CC BY-SA 4.0) and OSM labels (ODbL 1.0) | After the legal review of rule 5 |
| `p3_b0_dinov3` | As the Track A runs, with the DINOv3 encoder | DINOv3 License, after the legal review of rule 5 |
| `e_a1_deepglobe` | DeepGlobe | Never released (rule 2) |
