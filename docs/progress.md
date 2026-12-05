# Progress

## Decisions (2026-12-05)

The user approved these defaults before Phase 1.

1. The repository stays in its current folder. Data and runs live on D: through the user environment variables `ORX_DATA_DIR=D:\orx\data` and `ORX_RUNS_DIR=D:\orx\runs`.
2. The compute budget is 250 GPU-hours on the RTX 5080. The lite protocol applies wherever the full matrix would exceed it. The step count is set after the Phase 1 counts and the E-A2 pilot. The planning basis is 20,000 steps at batch 8, which costs 0.4 GPU-hours for B0 and 3.8 GPU-hours for ViT-L (compute only, from the benchmark). On that basis Track A needs about 45 GPU-hours with an encoder near B0 speed and about 220 GPU-hours with ViT-L. Track B needs about 12 or about 120 GPU-hours.
3. The user accepts the DINOv3 License. The weights come from `timm/vit_large_patch16_dinov3.sat493m`, which is not gated on Hugging Face. SAM 3 (`facebook/sam3`) is gated and is decided in Phase 5.
4. The user places a Kaggle API token in `%USERPROFILE%\.kaggle\kaggle.json`. It is used only for DeepGlobe. The token was not present on 2026-12-05.
5. The repository is public on GitHub as `M-Colley/open-road-extraction`, created in Phase 0 for CI.
6. No Phase 1 download exceeds 50 GB. The Dutch imagery in Phase 5 needs a new check.
7. SkyScapes registration and manual annotation are decided in Phase 5.

GPU-hours used: below 0.1 (benchmark only).

## Phase 0: scaffold and environment (2026-12-05)

Machine: Windows 11 Pro, Intel Core i7-14700K (28 logical CPUs), 63.7 GB RAM, NVIDIA GeForce RTX 5080 (16 GB, compute capability 12.0, driver 610.88). Free disk at the start: 22.3 GB on C: (repository drive) and 1,967 GB on D:.

| Step | Command | Outcome |
|---|---|---|
| Environment | `uv sync` | Python 3.14.4, torch 2.15.0+cu132, CUDA 13.2, cuDNN 9.26, GDAL 3.12.2, PROJ 9.8.1. |
| Lint | `uv run ruff check` and `uv run ruff format --check` | Pass. |
| Benchmark | `uv run orx env --benchmark` | Table below. Files in `results/env/`. |
| Smoke test | `uv run orx smoke` | Pass on the CPU in 25.5 to 40.5 s across four runs. Test IoU 0.728 on synthetic tiles. |
| Prose check | `mechcheck check` on README and docs prose in a LaTeX wrapper | Info-level findings only. Two fixed: unexpanded CVPRW and GSD. |
| Unit tests | `uv run pytest` | 52 tests pass in 17.5 s. The suite found one bug (smp models without `kwargs` failed to build), which is fixed. |
| CI | `.github/workflows/ci.yml` on push to `main` | Pass on Ubuntu, Windows, and macOS in run 47527409452 (commit 0c3f348). Run 47527305011 failed on all three systems because the action tag `astral-sh/setup-uv@v10` does not exist. |

### Benchmark

Settings: bf16 mixed precision, 512 x 512 crops, random weights, AdamW, 20 timed steps after 5 warmup steps. The batch size halves until one step fits under the CUDA memory cap.

| Model | Parameters | Batch | Train step | Train images/s | Inference images/s | Peak train memory |
|---|---|---|---|---|---|---|
| DLinkNet-34 (B0) | 31.1 M | 8 | 0.071 s | 113.1 | 342.1 | 4.96 GB |
| DINOv3 ViT-L/16 with DPT head | 342.7 M | 2 | 0.170 s | 11.8 | 47.4 | 8.62 GB |

B0 training throughput varied across three runs (122.9, 116.3, and 113.1 images/s). The table reports the last run. ViT-L at batch 1 reached 8.5 training images/s. Other processes held 3.7 GB of GPU memory during the benchmark.

### Problems found and fixed

1. GPU memory spill on Windows. ViT-L at batch 4 needed 11.5 GB and exceeded the free GPU memory. The driver moved 8.4 GB into shared system memory instead of raising an out-of-memory error, and training fell to 0.36 images/s. `limit_cuda_memory` now caps the PyTorch allocator at 85% of the free memory. The free memory comes from NVML because `cudaMemGetInfo` under Windows WDDM ignores memory held by other processes (it reported 14.6 GB free while 3.7 GB were in use).
2. Stale `last.ckpt`. Lightning 2.6 writes `save_last` only when a top-k checkpoint is saved. A run whose validation IoU stopped improving resumed from step 10 instead of step 30. A second, unmonitored checkpoint callback now overwrites `last.ckpt` after every validation. The smoke test checks the resume.
3. `.gitignore` pattern `data/` also excluded `src/orx/data/` from git and from ruff. The patterns are now anchored to the repository root.
4. Torch was selected with extras, so a plain `uv run` would replace the CUDA build with the PyPI CPU build. The torch builds are now dependency groups, and `cu132` is the default group.
5. `astral-sh/setup-uv` publishes no floating major tag. The workflow pins `v10.4.2`.

### Deviations from the plan

1. DINOv3 loads through timm (`vit_large_patch16_dinov3.sat493m`) inside `smp.DPT`, not through transformers. Both use the same weights under the DINOv3 License. `smp.DPT` reads four intermediate layers.
2. Torch uses the CUDA 13.2 wheels, because the RTX 5080 (sm_120) needs CUDA 12.8 or newer.
3. The smoke experiment uses a learning rate of 1e-3, because it starts from random weights. B0 keeps 2e-4.

### Known warnings

After a resume, Lightning replays the end of the restored epoch before any validation and warns that `val/iou` is missing. The best-checkpoint state comes from the checkpoint, and the next validation updates it. The warning has no effect.

### Open issues

1. Disk space. C: has about 18 GB free after the environment install. The Phase 1 SpaceNet download is 37.5 GB: PS-RGB and road labels for 5,149 chips (SN3: Vegas 989, Paris 310, Shanghai 1,198, Khartoum 283; SN5: Moscow 1,353, Mumbai 1,016), listed from the public bucket on 2026-12-05. No single file exceeds 50 GB. Data and runs need `ORX_DATA_DIR` and `ORX_RUNS_DIR` on D:.
2. ViT-L with a DPT head fits batch 2 at 512 x 512 px under the memory cap. Equal batch sizes across configurations need gradient accumulation (batch 8 as 2 x 4).

Phase 0 passed its acceptance criteria on 2026-12-05.
