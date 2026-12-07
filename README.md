# open-road-extraction

This repository reimplements the weakly supervised road extraction of Bonafilia et al. (2019) as open source. The original work trained DLinkNet-34 on OpenStreetMap labels and released neither code nor weights. The project also tests which methods from 2021 to 2026 improve road extraction under OpenStreetMap supervision. A second track extracts layered road features (drivable surface, lane lines, crosswalks, stop lines, arrows) from aerial imagery. The build plan is [docs/plan.md](docs/plan.md). The run log is [docs/progress.md](docs/progress.md).

## Status

Phases 0 to 4 of the build plan are complete. [docs/report.md](docs/report.md) reports the reproduction (E-A1), the ablation of methods from 2021 to 2026 (E-A2 to E-A5), and the recovery of roads missing from OpenStreetMap (E-A6). Track B (Phase 5) has not started.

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

## Commands

| Command | Purpose |
|---|---|
| `orx env [--benchmark]` | Report devices, memory, and package versions. Measure training and inference throughput. |
| `orx train --exp <name> --seed <n> [key=value ...]` | Train one configuration. A finished run is skipped, an interrupted run resumes, and `--force` retrains. |
| `orx eval --exp <name> --seed <n> --split val` | Write per-tile metric counts and a pooled summary. |
| `orx vectorize --exp <name> --seed <n> [--m7]` | Write the road graphs of a run's test predictions as a GeoPackage, optionally after the M7 post-processing. |
| `orx ablate --matrix <name> [--stage <stage>]` | Run the training, evaluation, M7, and E-A6 stages of a matrix in `configs/matrix/`. |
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

## Licenses

The code is Apache-2.0. Datasets and model weights keep their own licenses, which [docs/data_card.md](docs/data_card.md) and [docs/model_card.md](docs/model_card.md) list. OpenStreetMap data is © OpenStreetMap contributors and available under the ODbL. Figures in `results/` that show SpaceNet imagery or labels are adapted from SpaceNet 3 and SpaceNet 5 and are shared under the [Creative Commons Attribution-ShareAlike 4.0 International license](https://creativecommons.org/licenses/by-sa/4.0/). The data card names the sources.

## Citation

Cite this software with [CITATION.cff](CITATION.cff). Cite Bonafilia et al. (2019) for the original method and Zhou et al. (2018) for D-LinkNet.
