# open-road-extraction

This repository reimplements the weakly supervised road extraction of Bonafilia et al. (2019) as open source. The original work trained DLinkNet-34 on OpenStreetMap labels and released neither code nor weights. The project also tests which methods from 2021 to 2026 improve road extraction under OpenStreetMap supervision. A second track extracts layered road features (drivable surface, lane lines, crosswalks, stop lines, arrows) from aerial imagery. The report is [docs/report.md](docs/report.md). The build plan is [docs/plan.md](docs/plan.md), and the run log is [docs/progress.md](docs/progress.md).

## Status

Phases 0 to 5 of the build plan have run, and [docs/report.md](docs/report.md) reports every experiment in paper format. Phase 5 waits for the manual annotation of the gold test set T1. T1 tests the marking layers on municipal roads and the lane geometry of hypothesis H3d, and its tables in the report stay empty until the annotation. Phase 6 prepares the release with the report, this README, and the model and data cards.

## Results

Track A trained on SpaceNet imagery with OpenStreetMap labels and tested on human labels. The OpenStreetMap model exceeded a model trained on the human labels of DeepGlobe in tile IoU on Vegas and on none of the other four test targets, so H1 was not supported (E-A1). Of six components from 2021 to 2026, only self-training supported its hypothesis: completeness rose by 0.036 and correctness by 0.044 (E-A3). With the training runs as the unit of analysis, the completeness gain of 0.036 had a 95% CI of [0.015, 0.056] and missed the Holm-adjusted threshold (p = .089). A preregistered replication with six new runs per arm confirmed the gain: 0.039 [0.026, 0.052], p < .001, d = 3.82 (E-A8). These tests use the probability threshold 0.5. At thresholds tuned on validation data, the same runs gained 0.009 [-0.000, 0.018] in completeness (p = .052) and 0.065 [0.039, 0.091] in correctness (exploratory, `docs/report.md`, Appendix A.14). Fine-tuning the final model on the human labels of 48 chips raised IoU by 0.073 and the Average Path Length Similarity by 0.053 (E-A5). Training the baseline on the human labels of the same chips raised IoU by 0.165 and the Average Path Length Similarity by 0.200 (E-A7). It also narrowed the predicted roads from a median of 7.6 px to 5.1 px, against 4.7 px for the test labels (exploratory, Appendix A.15). Fine-tuning the final model on 10% of these labels closed 64% of the IoU difference. The final model recovered 74.2% of the length of deleted OpenStreetMap roads and 21.0% of the length of roads absent from OpenStreetMap (E-A6). Of the absent roads farther than 10 m from every mapped road, it recovered 13.8% (exploratory).

Track B trained on 8 cm Dutch aerial imagery with labels from the Dutch large-scale topography and the road marking register of Rijkswaterstaat. A layered head with one output per layer raised tile mIoU over a flat softmax head by 0.271 with real training and by 0.281 with synthetic pretraining (E-B1). A post-hoc control attributes 66% to 73% of this effect to the use of partial labels. SAM 3 without training segmented every labeled layer worse than the trained layered model (E-B5). The OpenDRIVE export of the predicted lanes loaded in netconvert and in CARLA 1.0, and all 213 roads kept their lane counts (E-B6).

`orx report --matrix <name>` regenerates every table of the report from `results/`.

## Quickstart

Install [uv](https://docs.astral.sh/uv/). Then install the environment for your hardware.

```
uv sync                                  # NVIDIA GPU with a driver that supports CUDA 13.2; macOS (MPS)
uv sync --no-group cu132 --group cpu     # CPU only on Linux and Windows
```

The CPU environment needs `uv run --no-sync` in place of `uv run`. Otherwise uv switches back to the default CUDA build.

Check the installation and measure throughput.

```
uv run orx env --benchmark
uv run orx smoke
```

`orx smoke` writes synthetic tiles and trains DLinkNet-34 on the CPU for 60 steps. The run stops halfway, resumes from its checkpoint, and ends with an evaluation. Set `ORX_DATA_DIR` and `ORX_RUNS_DIR` to keep data and runs on another drive.

### Reproduce an experiment

Each experiment is a matrix in `configs/matrix/`. The commands below download the Track A data (about 38 GB of SpaceNet imagery and the OpenStreetMap snapshots), build the labels and the block split, run the ablation E-A3, and fill its tables. `results/phase3/compute.csv` lists the GPU-hours of each stage on one RTX 5080.

```
uv run orx data spacenet
uv run orx data osm
uv run orx labels
uv run orx split
uv run orx ablate --matrix e_a3
uv run orx report --matrix e_a3
```

Track B starts with `orx data nl` and `orx labels --dataset nl`. DeepGlobe needs Kaggle credentials, and T1 needs manual annotation in Label Studio. [docs/progress.md](docs/progress.md) lists the command and the outcome of every step.

## Commands

| Command | Purpose |
|---|---|
| `orx env [--benchmark]` | Report devices, memory, and package versions. Measure training and inference throughput. |
| `orx data <source>` | Download SpaceNet (`spacenet`), the OpenStreetMap snapshots (`osm`), Massachusetts, DeepGlobe, or the Dutch Track B data (`nl`). |
| `orx labels [--dataset nl]` | Rasterize the OpenStreetMap labels of Track A or the five layers of Track B. |
| `orx split` | Assign the Track A chips to train, validation, and test by block. |
| `orx card` | Fill the tables of the data card. |
| `orx synth --name <set> --n <scenes>` | Render synthetic layered scenes into `data/synth/<set>`. |
| `orx gold --stage <stage>` | Build the gold test set T1: tile selection, Label Studio tasks and server, label rasters, and annotator agreement. |
| `orx train --exp <name> --seed <n> [key=value ...]` | Train one configuration. A finished run is skipped, an interrupted run resumes, and `--force` retrains. |
| `orx eval --exp <name> --seed <n> --split val` | Write per-tile metric counts and a pooled summary. |
| `orx vectorize --exp <name> --seed <n> [--m7]` | Write the road graphs of a run's test predictions as a GeoPackage, optionally after the M7 post-processing. |
| `orx ablate --matrix <name> [--stage <stage>]` | Run one stage or all stages of a matrix: training, evaluation, SAM 3, threshold tuning, M7, E-A6, the analyses of the width and the label offsets, lanes, export, and the CARLA check. |
| `orx report --matrix <name>` | Copy run outputs to `results/`, test the matrix, and fill the tables of `docs/report.md`. |
| `orx smoke` | Run the end-to-end test on synthetic tiles. |

Configs merge in this order: `configs/defaults.yaml`, `configs/data/`, `configs/model/`, `configs/exp/`, and command-line overrides.

## Benchmark

`orx env --benchmark` measured these values on an NVIDIA GeForce RTX 5080 (16 GB) with bf16 mixed precision, 512 x 512 crops, and random weights.

| Model | Parameters | Batch | Train images/s | Inference images/s | Peak train memory |
|---|---|---|---|---|---|
| DLinkNet-34 (B0) | 31.1 M | 8 | 113.1 | 342.1 | 5.0 GB |
| DINOv3 ViT-L/16 with DPT head | 342.7 M | 2 | 11.8 | 47.4 | 8.6 GB |

The ViT-L model exceeded the GPU memory cap at batch 4. The raw files are in `results/env/`.

## Limitations

- Each OpenStreetMap configuration of E-A1 trained on 350 to 438 km² of imagery. The original model trained on about 1.8 million tiles, so E-A1 tests the OpenStreetMap advantage at the scale of SpaceNet. The original study took its test labels from Singh et al. (2018), who drew roads about 12 m wide. With 12 m test labels, the DeepGlobe model led on all four SpaceNet cities (exploratory, `docs/report.md`, Appendix A.9).
- The Track B test labels of T2 are automatic and partial. Lane lines occur in 51 of the 800 test blocks, and crossings in 1.
- H3d and every comparison on gold labels wait for the annotation of T1.
- E-A2, E-A4, and E-B3 ran one seed per arm, E-A8 ran six, and the other arms ran three. With three training runs per arm as the unit of analysis, H2d and H3b lose their support (`docs/report.md`, Section 4.11). Six new runs per arm restored the support of H2d at the threshold 0.5 (Section 4.12).
- Nobody reviewed the missing-road candidates of E-A6.
- The CARLA check covers loading the export, lane counts, lane widths, and a car resting on the road. Driving behavior on the exported network remains untested.

## Licenses

The code is Apache-2.0. Datasets and model weights keep their own licenses, which [docs/data_card.md](docs/data_card.md) and [docs/model_card.md](docs/model_card.md) list. OpenStreetMap data is © OpenStreetMap contributors and available under the ODbL. Figures in `results/` that show SpaceNet imagery or labels are adapted from SpaceNet 3 and SpaceNet 5 and are shared under the [Creative Commons Attribution-ShareAlike 4.0 International license](https://creativecommons.org/licenses/by-sa/4.0/). Figures that show Dutch aerial imagery use the orthophoto of Beeldmateriaal Nederland under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). DeepGlobe, Massachusetts, and SkyScapes data are limited to research use and are never redistributed. No weights are released yet. The default released weights are trained only on commercially usable data, and weights derived from DINOv3 carry the DINOv3 License. The data card names the sources.

## Citation

Cite this software with [CITATION.cff](CITATION.cff). Cite Bonafilia et al. (2019) for the original method and Zhou et al. (2018) for D-LinkNet.
