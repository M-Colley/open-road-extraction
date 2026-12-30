# CLAUDE.md

This repository is an open reimplementation of Meta's weakly supervised road extraction (Bonafilia et al., CVPRW 2019). It adds a controlled ablation of 2021 to 2026 methods and a prototype for imagery to layered road features. The build plan is `docs/plan.md`. The run log with commands, outcomes, and open issues is `docs/progress.md`.

## Execution protocol

Execute the phases in Section 10 of `docs/plan.md` in order. A phase starts only when the previous phase passes its acceptance criteria. Commit after every completed step with a descriptive message. Keep `docs/progress.md` current with what ran, the exact command, the outcome, and open issues.

## Rules

1. Reuse libraries. Custom code is limited to glue, the D-LinkNet center block and decoder, and the synthetic layer renderer. The stack is listed below.
2. Use permissive licenses (Apache-2.0, MIT, BSD) for all code dependencies. Record every dataset license in `docs/data_card.md` and every weight license in `docs/model_card.md`.
3. Keep the code platform independent. Use `pathlib`, Python entry points, and pip wheels. rasterio and pyproj bundle GDAL and PROJ. Pipeline steps are Python commands. Do not add bash or PowerShell scripts.
4. Make every step re-runnable and cached. A step skips valid existing outputs. `--force` recomputes. A failed training run resumes from its last checkpoint.
5. Never invent, estimate, or extrapolate a result. Report failures with the command and the relevant log excerpt.
6. Use lower-tier models (Sonnet, Haiku) through subagents for mechanical work: download scripts, unit tests, boilerplate, and plotting. Keep planning, experiment design, statistics, and interpretation on the top-tier model.
7. Write prose in the HCI style: short declarative sentences, claims before evidence, no dashes as punctuation, no marketing words, one paragraph per line. Check README and report prose with mechcheck (https://github.com/M-Colley/mechcheck). In LaTeX, use `\autoref` and `\citet`.
8. Stop and ask the user before: choosing the project folder; accepting gated model licenses with their Hugging Face account (DINOv3, SAM 3); using Kaggle credentials; registering for SkyScapes; any single download above 50 GB; any manual annotation; exceeding the agreed compute budget; creating the public GitHub repository.

## Environment and commands

- Install with `uv sync`. The default dependency group `cu132` installs the CUDA 13.2 build of torch, and macOS gets the PyPI build. CPU only: `uv sync --no-group cu132 --group cpu`, then `uv run --no-sync` (CI does this). A plain `uv run` switches back to `cu132`. Commit `uv.lock`.
- Python version: `.python-version`. Auto-fix first: `uv run ruff check --fix` and `uv run ruff format`. Test with `uv run pytest` and `uv run orx smoke`.
- `ORX_DATA_DIR` and `ORX_RUNS_DIR` move data and runs to another drive. The defaults `data/` and `runs/` are gitignored. `results/` holds committed per-run CSV and per-tile metrics.
- Config merge order: `configs/defaults.yaml`, `configs/data/<data_config>.yaml`, `configs/model/<model_config>.yaml`, `configs/exp/<exp>.yaml`, then CLI dotlist overrides such as `train.max_steps=100`. An experiment file may start with `extends: <exp>` to merge over another experiment file. A matrix file may start with `extends: <matrix>`, give an experiment as `{exp: <name>, seeds: [...]}`, and set `eval_targets`.
- Runs live in `runs/<name>/seed<k>`. `done.json` marks a finished run. A run without it resumes from `checkpoints/last.ckpt`.

## CLI

Planned: `orx env [--benchmark]`, `orx data <source>`, `orx labels`, `orx split`, `orx card`, `orx train --exp <yaml> --seed <n>`, `orx eval`, `orx vectorize`, `orx ablate --matrix <yaml>`, `orx report --matrix <yaml>`, `orx smoke`. Implemented: `env`, `data`, `labels`, `split`, `card`, `synth`, `gold`, `train`, `eval`, `vectorize`, `ablate`, `report`, `smoke`. `orx data nl` and `orx labels --dataset nl` build Track B. `orx synth --name <set> --n <scenes> [--gallery <file>] [<key>=<value>]` renders synthetic layered scenes into `data/synth/<set>`. `orx eval --target <name>|all` evaluates the targets in `eval.targets`. `orx ablate --stage labels|train|eval|zeroshot|threshold|m7|missing|width|offsets|lanes|export|carla|all` runs one stage of a matrix. `labels` writes the label sets of E-A10 (`orx.data.label_errors`) for a matrix with a `labels` section. The train stage gives every training run its own process, so a CUDA error ends with its run. `zeroshot` runs E-B5 (`orx.zeroshot`, SAM 3 without training) for a matrix with a `zeroshot` section, and the train and eval stages skip experiments with `zeroshot: true`. `m7` tunes the graph post-processing of the experiments listed under `m7` (a matrix may set another grid with `m7_grid` and another output tag with `m7_tag`, as `e_a3_m7w` does), `threshold` tunes the probability threshold of every run on its validation tiles and evaluates the targets with it for a matrix with a `threshold` section, as the matrices `<name>_tuned` do (outputs tagged `tuned`, which `report.ckpt: best_tuned` reads; `orx report --matrix tuned` then joins the tests at 0.5 and at the tuned thresholds), `missing` runs E-A6 (`orx.conflate`) for a matrix with a `missing` section, `width` measures the local width of the predicted roads by lane count and threshold (`orx.width`) for a matrix with a `width` section, as `e_a1_width` and `e_a9_width` do (`width.tag` keeps the outputs of other settings apart, as in `e_a9_width_low`, and `width.thresholds: tuned` uses the tuned threshold of each run), `offsets` measures the spread of the training labels and the predictions around the road centers (`orx.offsets`) for a matrix with an `offsets` section, as `e_a9_offsets` does, and `lanes` and `export` run E-B6 (`orx.lanes`, `orx.export`) for a matrix with `lanes` and `export` sections. `orx report --matrix e_b6` tests H3d. `orx ablate --matrix e_a9 --stage all` trains and evaluates E-A9, the OSM arm of E-A1 without the Dice term, and `orx report --matrix e_a9_width` tests it. `orx ablate --matrix e_a10 --stage all`, then `--stage width` with the matrices `e_a10_width` and `e_a10_width_tuned`, run E-A10, which separates the errors of the OSM labels, and `orx report --matrix e_a10` tests it (`orx.factorial`). netconvert comes from the eclipse-sumo wheel and always runs with the wheel's own `SUMO_HOME` (`orx.export.netconvert`). `carla` (`orx.carla_check`) checks the export in version 1.0 of the driving simulator Car Learning to Act (CARLA): the client library reads the OpenDRIVE file, and a CARLA server loads it in standalone mode when `ORX_CARLA_SERVER` names the server executable of a CARLA package. `orx vectorize --exp <name> --seed <n> [--m7]` writes the road graphs of a run as a GeoPackage. `orx gold --stage select|tasks|serve|labels|agree` builds the gold test set T1: tile selection, Label Studio tasks, Label Studio itself (`--annotator annotator1|annotator2`), label rasters from an export (`--export <file>`), and annotator agreement. The labels stage also writes the evaluation manifest of the annotator. `orx ablate --matrix t1_nl --stage eval` evaluates the Track B runs on T1 (targets `t1_nl` and `t1_ch`), and `orx report --matrix t1_nl` and `--matrix t1_ch` fill the T1 tables. `orx ablate --matrix e_b5_t1_nl --stage all` repeats E-B5 on T1, and `orx report --matrix e_b5_t1_nl` and `--matrix e_b5_t1_ch` fill its tables. Add each command in the phase that needs it.

## Layout

```
pyproject.toml  uv.lock  LICENSE (Apache-2.0)  CITATION.cff  README.md  CLAUDE.md
configs/{data,model,exp,matrix,synth}/*.yaml  configs/defaults.yaml
src/orx/
  cli.py config.py paths.py envinfo.py smoke.py train.py evaluate.py losses.py metrics.py viz.py
  optim.py graph.py vectorize.py conflate.py markings.py layer_metrics.py lanes.py export.py
  carla_check.py zeroshot.py width.py offsets.py thresholds.py factorial.py
  ablate.py report.py stats.py analysis.py figures.py
  data/{dataset,datamodule,synth_roads,download,spacenet,osm,deepglobe,massachusetts,tiles,labels,label_errors,splits,noise,card,pseudo}.py
  data/{nl,nl_labels,layer_dataset,synth_layers,gold}.py   Track B
  models/{dlinknet,factory,satlas}.py
  third_party/apls/   vendored CosmiQ APLS at a pinned commit with its license and PATCHES.md
tests/  docs/{plan,progress,preregistration,data_card,model_card,report}.md  results/
data/  runs/        gitignored
```

## Stack

| Purpose | Package | License |
|---|---|---|
| Deep learning | torch, torchvision | BSD-3 |
| Training loop, devices, bf16, checkpoints, CSV logs | lightning | Apache-2.0 |
| Encoders and decoders (UNet, UPerNet, DPT) | segmentation-models-pytorch, timm | MIT, Apache-2.0 |
| clDice loss, Gaussian sliding-window inference | monai | Apache-2.0 |
| DINOv3 and SAM 3 loading | transformers, huggingface_hub | Apache-2.0 |
| LoRA fine-tuning (optional) | peft | Apache-2.0 |
| Satlas weights, geo samplers (optional) | torchgeo | MIT |
| Joint image and mask augmentation | torchvision.transforms.v2 or kornia | BSD-3, Apache-2.0 |
| Raster and vector IO, tile math | rasterio, shapely, pyproj, geopandas, pyarrow, mercantile | BSD-3, BSD-3, MIT, BSD-3, Apache-2.0, BSD-3 |
| OSM access | requests with our Overpass QL (`orx.data.osm`) | Apache-2.0 |
| Skeletons and graphs | scikit-image, skan, networkx | BSD-3 |
| Statistics and tables | scipy, statsmodels, pandas | BSD-3 |
| Synthetic rendering | opencv-python-headless | Apache-2.0 |
| Plots | matplotlib | PSF-based |
| Configs | omegaconf | BSD-3 |
| Simulation export and checks | eclipse-sumo (netconvert), sumolib, carla (client library; the CARLA server package is a separate download) | EPL-2.0 or GPL-2.0-or-later, used under EPL-2.0; MIT |
| Annotation | CVAT or Label Studio | MIT, Apache-2.0 |

AlbumentationsX is AGPL-3.0 and stays out. If torchvision v2 lacks a needed transform, pin `albumentations==2.0.8` (MIT). CI runs `pytest` and `orx smoke` on CPU on Ubuntu, Windows, and macOS.

## Licensing

Code is Apache-2.0. SpaceNet is CC BY-SA 4.0, and derived label rasters share alike. OSM and Overture are ODbL with the attribution "© OpenStreetMap contributors", and derived databases remain ODbL. PDOK imagery is CC BY 4.0. BGT and RWS are expected to be CC0 and need verification. DeepGlobe, Massachusetts, SkyScapes, and Argoverse 2 are limited to research or non-commercial use. They are never redistributed, and weights trained on them inherit the restriction. The default released weights use only commercially usable data. Weights derived from DINOv3 carry the DINOv3 License.

@AGENTS.md
