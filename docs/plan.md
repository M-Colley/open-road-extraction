# Build plan: open-road-extraction

Open reimplementation of Meta's weakly supervised road extraction (Bonafilia et al., CVPRW 2019), upgraded with 2021 to 2026 methods, with a controlled ablation, plus a prototype for imagery to layered road features. Executor: a Claude Code instance running on the user's PC. Plan date: 2026-12-05.

## 0. Instructions for the executing agent

Read this whole file before acting. Execute the phases in Section 10 in order. Each phase lists acceptance criteria, and the next phase starts only when they pass. Commit after every completed step with a descriptive message. Keep `docs/progress.md` current with what ran, the exact command, the outcome, and open issues.

Rules:

1. Reuse libraries. Custom code is limited to glue, the D-LinkNet center block and decoder, and the synthetic layer renderer. Section 4 lists the stack.
2. Use permissive licenses (Apache-2.0, MIT, BSD) for all code dependencies. Record every dataset and weight license in `docs/data_card.md` and `docs/model_card.md`.
3. Keep the code platform independent. Use `pathlib`, Python entry points, and pip wheels (rasterio and pyproj bundle GDAL and PROJ). Pipeline steps are Python commands, never bash or PowerShell scripts.
4. Make every step re-runnable and cached. A step skips valid existing outputs, `--force` recomputes, and a failed training run resumes from its last checkpoint.
5. Never invent, estimate, or extrapolate a result. Report failures with the command and the relevant log excerpt.
6. Use lower-tier models (Sonnet, Haiku) through subagents for mechanical work: download scripts, unit tests, boilerplate, plotting. Keep planning, experiment design, statistics, and interpretation on the top-tier model.
7. Write prose in the user's HCI style: short declarative sentences, claims before evidence, no dashes, no marketing words, one paragraph per line. Check README and report prose with https://github.com/M-Colley/mechcheck. In LaTeX, use `\autoref` and `\citet`.
8. Stop and ask the user before: choosing the project folder; accepting gated model licenses with their Hugging Face account (DINOv3, SAM 3); using Kaggle credentials; registering for SkyScapes; any single download above 50 GB; any manual annotation; exceeding the agreed compute budget; creating the public GitHub repository.

## 1. Background

Facts from Bonafilia, Yang, Gill, and Basu (CVPRW 2019) and the 2019 Meta AI blog post:

- Model: a modified DLinkNet-34, the DeepGlobe 2018 winner (Zhou et al., 2018). BatchNorm was replaced by GroupNorm because large inputs forced small batches.
- Labels: every edge of every OSM road vector rasterized as a 5 px line. All roads share this width.
- Tiles: zoom 15 tiles rendered at 2048 x 2048 px (about 0.6 m/px at the equator). Training used random 1024 x 1024 crops.
- Weak supervision heuristic: tiles with fewer than 25 mapped roads were discarded, because sparsely mapped tiles often contain only major roads. About 1.8 million tiles passed.
- Loss and optimizer: the paper states "typical loss functions and optimizers". D-LinkNet used BCE plus Dice with Adam.
- Results, single pass without TTA or post-processing: DeepGlobe validation IoU 0.565 with OSM-only training and 0.6352 after DeepGlobe fine-tuning. Cross-dataset IoU of a DeepGlobe-trained versus an OSM-trained DLinkNet-34: SpaceNet Paris 0.161 vs 0.324, Vegas 0.172 vs 0.425, Shanghai 0.171 vs 0.249, Khartoum 0.184 vs 0.312, Massachusetts (Mnih) 0.399 vs 0.464. SpaceNet labels were rasterized as in Singh et al. (2018).
- Released: the RapiD editor (open source), the Map With AI service, and predicted roads (later distributed in Daylight as ML Roads). Model code and weights were never released.

## 2. Research questions and hypotheses

RQ1 Reproduction: Does an open reimplementation trained on OSM labels reproduce the generalization advantage over a DeepGlobe-trained model?

- H1: The OSM-trained model reaches higher IoU than the DeepGlobe-trained model on every SpaceNet city and on Massachusetts.

RQ2 Modernization: Which components from 2021 to 2026 improve road extraction under OSM supervision, measured against human labels?

- H2a: A remote sensing foundation encoder outperforms the ImageNet ResNet-34.
- H2b: A topology loss increases APLS.
- H2c: Noise-aware targets and date-matched OSM labels increase IoU and relaxed F1.
- H2d: One round of self-training increases completeness and lowers correctness by at most 2 points.
- H2e: A current training recipe improves all metrics at equal compute.

RQ3 Layered road features: Does imagery to layered road features (drivable surface, lane lines, crosswalks, stop lines, arrows) yield more accurate lane-level geometry than the OSM to SUMO path?

- H3a: Multi-label layered heads match or outperform a flat multi-class head.
- H3b: Synthetic layered pretraining plus real fine-tuning outperforms real-only training.
- H3c: Lane-line F1 drops strongly from 8 cm to 30 cm GSD.
- H3d: Lane count and lane width errors are lower than those of `netconvert --osm-files`.

Commit these hypotheses to `docs/preregistration.md` before the first Phase 3 and Phase 5 runs. The commit hash serves as the timestamp. Null and negative outcomes are reported with the same care as positive ones.

## 3. Assessment of the layered road features idea

The idea is strong for geometry. Paint defines lanes on real roads, and a layer stack of surface, lines, and special markings stores lane geometry that OSM reduces to a centerline plus a `lanes` tag. Training data is also simulatable, because compositing paint layers onto a road surface yields exact labels without annotation.

Four limits apply. First, a raster layer stack drives visual and sensor simulation directly, e.g., as ground textures. Traffic simulators (SUMO, CARLA, any OpenDRIVE consumer) still need a lane graph with junction connectivity, driving direction, right of way, and speed. Imagery shows only part of this, so the lossy step moves from OSM to SUMO conversion into raster to graph inference. Experiment E-B6 measures this loss. Second, markings are 10 to 15 cm wide. Reliable extraction needs aerial imagery at 15 cm GSD or finer, and the 30 to 60 cm satellite imagery Meta used is marginal (H3c). Open imagery at 8 to 20 cm exists for the Netherlands, Switzerland, France, and many US states, with no global coverage. Third, occlusion by trees, vehicles, and shadows and worn or missing paint break purely marking-based inference, especially on rural roads. Fourth, synthetic layers carry a sim-to-real gap, so real test labels remain mandatory.

The plan therefore combines both tracks. Track A supplies network topology, and Track B supplies lane-level geometry and markings.

## 4. Repository and software

Default folder: `~/code/open-road-extraction` (confirm with the user).

```
open-road-extraction/
  pyproject.toml  uv.lock  LICENSE (Apache-2.0)  CITATION.cff  README.md  CLAUDE.md
  configs/{data,model,exp}/*.yaml
  src/orx/
    cli.py                    # single entry point: orx <command>
    data/{spacenet,osm,deepglobe,massachusetts,nl,tiles,rasterize,splits,synth_layers}.py
    models/{dlinknet,factory,heads}.py
    train.py losses.py metrics.py graph.py conflate.py markings.py export.py stats.py viz.py
  third_party/apls/           # vendored CosmiQ APLS, pinned commit, with its license file
  tests/                      # pytest
  docs/{preregistration,data_card,model_card,progress,report}.md
  results/                    # per-run CSV and per-tile metrics, committed
  data/  runs/                # gitignored
```

CLI: `orx env [--benchmark]`, `orx data <source>`, `orx labels`, `orx split`, `orx train --exp <yaml> --seed <n>`, `orx eval`, `orx vectorize`, `orx ablate --matrix <yaml>`, `orx report`, `orx smoke`.

| Purpose | Package | License |
|---|---|---|
| Deep learning | torch, torchvision | BSD-3 |
| Training loop, device selection (CUDA, MPS, CPU), bf16, checkpoints, CSV logs | lightning | Apache-2.0 |
| Encoders and decoders (UNet, UPerNet, DPT) | segmentation-models-pytorch, timm | MIT, Apache-2.0 |
| clDice loss, Gaussian sliding-window inference | monai | Apache-2.0 |
| DINOv3 and SAM 3 loading | transformers, huggingface_hub | Apache-2.0 |
| LoRA fine-tuning (optional) | peft | Apache-2.0 |
| Satlas weights, geo samplers (optional) | torchgeo | MIT |
| Joint image and mask augmentation | torchvision.transforms.v2 or kornia | BSD-3, Apache-2.0 |
| Raster and vector IO, tile math | rasterio, shapely, pyproj, geopandas, pyarrow, mercantile | BSD-3, BSD-3, MIT, BSD-3, Apache-2.0, BSD-3 |
| OSM access | osmnx (Overpass, attic dates), overturemaps | MIT, MIT |
| Skeletons and graphs | scikit-image, skan, networkx | BSD-3 |
| Statistics and tables | scipy, statsmodels, pandas | BSD-3 |
| Synthetic rendering | opencv-python-headless | Apache-2.0 |
| Plots | matplotlib | PSF-based |
| Simulation export and checks | scenariogeneration (OpenDRIVE), eclipse-sumo (netconvert), lanelet2 (optional) | MPL-2.0, EPL-2.0, BSD-3 |
| Annotation | CVAT or Label Studio | MIT, Apache-2.0 |

AlbumentationsX is AGPL-3.0 and stays out. If torchvision v2 lacks a needed transform, pin `albumentations==2.0.8` (MIT). Manage the environment with `uv` and commit `uv.lock`. GitHub Actions CI runs `pytest` and `orx smoke` on CPU on Ubuntu, Windows, and macOS.

## 5. Data

### 5.1 Track A: road centerlines

| Dataset | Role | Access | License |
|---|---|---|---|
| SpaceNet 3 roads: Vegas 989, Paris 310, Shanghai about 1,000, Khartoum 283 chips; 1300 x 1300 px WorldView-3 PS-RGB, 16 bit, 0.3 m; human centerlines with lane_number, road_type, paved | Imagery for OSM-supervised training; human labels for validation and test | Per file over HTTPS, no AWS account: `https://spacenet-dataset.s3.amazonaws.com/spacenet/SN3_roads/train/AOI_*/PS-RGB/` and `.../geojson_roads_speed/` | CC BY-SA 4.0 |
| SpaceNet 5 roads: Moscow, Mumbai | Additional training geography; out-of-distribution test | Same bucket, `spacenet/SN5_roads/train/` | CC BY-SA 4.0 |
| OSM via Overpass (osmnx) | Labels at the imagery date: set `[date:"YYYY-MM-DDT00:00:00Z"]` in `ox.settings.overpass_settings` | overpass-api.de | ODbL |
| OSM via Overture transportation segments | Current labels | `overturemaps download --bbox=... --type=segment` | ODbL |
| DeepGlobe roads: 6,226 labeled 1024 x 1024 tiles, 0.5 m, Thailand, India, Indonesia | Training data for the DeepGlobe baseline in the reproduction table | Kaggle (user token) | Check terms; no redistribution |
| Massachusetts roads (Mnih, 2013): 1500 x 1500 px, 1 m, 49 test images | Out-of-distribution test from the paper | Toronto site or Kaggle | Check terms; labels are OSM-derived |

Preprocessing:

1. Convert 16 bit to 8 bit with a per-chip 2nd to 98th percentile stretch per band. Store the parameters.
2. Resample all Track A imagery to 0.6 m (bilinear for images, nearest for masks). SpaceNet chips become 650 x 650 px. Keep the 0.3 m originals for Track B proxy tests.
3. OSM road filter: keep `highway` in {motorway, trunk, primary, secondary, tertiary, unclassified, residential, living_street, service} plus the `_link` variants. Drop footway, path, cycleway, steps, bridleway, construction, proposed. `track` is a config switch.
4. Meta label: buffer every edge by 1.5 m (5 px at 0.6 m) in the chip's UTM CRS and rasterize. Variant: class-aware width from the `width` tag, then `lanes` times a class lane width (3.0 m urban, 3.5 m motorway), then class defaults.
5. Tile filter: for each chip, take the zoom 15 tile containing its centroid (`mercantile`), count OSM road ways intersecting that tile, and keep the chip if the count is at least 25. E-A4 sweeps {0, 10, 25, 50}.
6. Splits: group chips by zoom 15 tile (spatial blocks) and assign blocks to train, val, and test at 70/10/20 per city with a seeded hash. Leave-one-city-out (LOCO) splits test geographic generalization. Validation and test use human labels. Thresholds and checkpoints are selected on validation only.
7. Imagery dates: take acquisition dates from SpaceNet documentation or image metadata and record the source. If no date is available, ask the user.
8. Noise characterization on training blocks, OSM versus human labels: omission rate (human centerline length farther than 3 m from OSM), commission rate, median lateral offset, and the difference between date-matched and current OSM. The table goes into `docs/data_card.md`.

Volume: SpaceNet 3 PS-RGB is about 26 GB raw (10 MB per chip) and about 4 GB after 8-bit conversion at 0.6 m.

### 5.2 Track B: layered road features

| Dataset | Role | License |
|---|---|---|
| Netherlands PDOK aerial orthophoto RGB, 8 cm (Beeldmateriaal Nederland); verify current layer names | Primary imagery | CC BY 4.0 |
| BGT `wegdeel` polygons: carriageway function as drivable surface; cycle lane, footway, parking as optional layers | Drivable surface labels | Open data; verify (expected CC0) |
| Rijkswaterstaat marking datasets in `rws_1gis` (line, area, and point markings; successor of the frozen DTB) | Real marking labels on national roads | CC0; verify schema and positional accuracy |
| DLR SkyScapes: Munich, 13 cm, 12 lane-marking classes | Literature benchmark; arXiv:2410.05717 reports 12 models on aerial lane markings | Non-commercial; registration |
| Argoverse 2 HD maps plus public orthophotos of the AV2 cities (optional) | Marking types, drivable areas, crosswalks | CC BY-NC-SA 4.0 |
| Synthetic layered scenes (Section 7.3) | Pretraining with exact labels | Apache-2.0 (ours) |
| Gold test set (Section 7.4) | Final real evaluation | CC BY 4.0 (ours) |

Select three Dutch regions: dense urban, suburban, and rural with a motorway. Hold out one complete region for testing. Estimate the label-to-image shift per tile by cross-correlating rasterized labels with an image response (white top-hat for markings, gradient magnitude for surface edges). Report the shift distribution and correct shifts above 2 px.

## 6. Track A methods

### 6.1 B0: faithful reimplementation

- Architecture: DLinkNet-34. ImageNet ResNet-34 encoder from `smp.encoders.get_encoder`. Center block of cascaded dilated 3 x 3 convolutions with rates 1, 2, 4, 8, whose outputs are summed. LinkNet decoder with transposed convolutions. Every BatchNorm becomes GroupNorm with 32 groups, initialized from the BN affine parameters. Implement from the D-LinkNet paper in `models/dlinknet.py` and unit test output shapes. Copy code from the D-LinkNet reference repository only if its license permits.
- Input: 512 x 512 crops at 0.6 m. Meta used 1024 crops; SpaceNet chips are only 650 px at 0.6 m. Record this deviation.
- Loss: BCE plus soft Dice. Optimizer: Adam, lr 2e-4, reduced by a factor of 0.2 on plateau.
- Augmentation: horizontal, vertical, and diagonal flips; HSV jitter; small shift, scale, and rotation.
- Inference: single pass, no TTA, threshold 0.5, as in the paper's reported results.
- Fidelity check: one single-seed BatchNorm variant in E-A2.

### 6.2 Modern components (config switches)

| ID | Component | Specification |
|---|---|---|
| M1 | Encoder | Pilot four candidates with one seed each and select by validation APLS: ConvNeXt-T (timm, ImageNet); SatlasPretrain Swin-V2-B with NAIP aerial weights (torchgeo; verify license); DINOv3 ViT-L/16 SAT-493M (`facebook/dinov3-vitl16-pretrain-sat493m`, pretrained on Maxar 0.6 m imagery, the domain and GSD of Meta's training data) loaded with transformers plus a DPT head on four intermediate layers; fallback DINOv2 ViT-B (Apache-2.0). Fine-tune ViTs with layer-wise lr decay or LoRA. |
| M2 | Topology loss | BCE plus Dice plus clDice (`monai.losses.SoftDiceclDiceLoss`). Skeleton Recall loss (Kirchhoff et al., 2024; official code) replaces clDice if clDice is too slow. |
| M3 | Noise-aware targets | Class-aware widths plus an ignore band: pixels between the label edge and twice the label half-width get zero loss weight. |
| M4 | Date-matched OSM | Overpass attic snapshot at the imagery date, compared with current Overture data. |
| M5 | Self-training | The teacher predicts on training tiles. New target: OSM roads plus teacher pixels with p > τ_high in components longer than 30 m. Pixels with τ_low < p < τ_high are ignored. The student is retrained from scratch with strong augmentation. τ values are tuned on validation. M5 doubles training cost. |
| M6 | Training recipe | AdamW (weight decay 1e-4), cosine schedule with warmup, bf16 mixed precision, EMA weights, scale, blur, and color augmentation, D4 TTA with MONAI Gaussian sliding-window inference. |
| M7 | Graph post-processing | Skeleton (scikit-image) to graph (skan, networkx); prune spurs below 10 m; close gaps between endpoints closer than 15 m with a direction difference below 30 degrees and mask support; simplify at 1 m; write GeoPackage. Tune the three thresholds on validation. M7 needs no retraining. |

The full model F combines every component that improves validation metrics in the pilot.

Stretch goals: (S1) SAM-Road (Hetang et al., CVPRW 2024) as a graph-native baseline after a license check. (S2) The next step proposed in the paper: fine-tune F with 1%, 5%, and 10% of the SpaceNet human-labeled training blocks (E-A5).

### 6.3 Missing-road detection

This is the use case Meta deployed. Delete 20% of OSM road ways in test blocks, stratified by road class, with three seeds. Run the model, convert its output to a graph, and conflate against the remaining OSM with a 5 m buffer. Report precision and recall of the recovered roads against human labels. Export candidates as GeoJSON for review in RapiD or JOSM.

## 7. Track B methods

### 7.1 Layer stack

L0 drivable surface. L1 lane lines with attributes solid or dashed and white or yellow. L2 crosswalks. L3 stop and give-way lines, including shark teeth. L4 arrows and symbols. Optional L5 cycle lanes, sidewalks, and parking. Layers overlap because markings lie on the surface, so the model predicts one sigmoid channel per layer.

### 7.2 Model

Use the best Track A encoder family with a UNet or UPerNet decoder at full 8 cm resolution, five output channels, per-layer BCE plus Dice, clDice on L1, and inverse-frequency layer weights. The flat baseline uses one softmax over {background, surface, line, crosswalk, stop line, arrow}, with markings taking precedence over surface.

### 7.3 Synthetic layered generator (`data/synth_layers.py`)

Render in this order: base surface (asphalt or concrete texture, color variation, patches, cracks, manholes); lane lines with widths, dash lengths, and gaps from national guidelines (CROW in the Netherlands, RMS in Germany; cite the values used); special markings (zebra crossings, stop lines, shark teeth, arrows from vector templates); wear and fading; occluders (vehicles, tree crowns, building shadows); sensor model (render at four times the target resolution with antialiasing, downsample to the target GSD, then apply a blur PSF, noise, and JPEG compression). Composite scenes onto real orthophoto backgrounds using BGT non-road masks. Labels come from the same geometry and are therefore exact. Every scene is seeded, and all parameters are logged.

### 7.4 Gold test set (requires the user)

Select 60 tiles of 512 x 512 px at 8 cm from the held-out Dutch region and 20 out-of-distribution tiles, e.g., from SWISSIMAGE 10 cm (verify terms). The agent pre-annotates with the trained model and SAM 3 and exports CVAT tasks. The user corrects lane-line polylines with type, polygons for crosswalks, surface fixes, and arrows, and short polylines for stop lines. A second annotator labels 20% of the tiles, and agreement is reported as IoU and Cohen's κ.

### 7.5 Zero-shot baseline

SAM 3 (Carion et al., 2025) with noun-phrase prompts: "road", "crosswalk", "road marking", "lane line", "arrow marking". Check the SAM License before use.

### 7.6 Stacked models and simulation export

1. Vectorizer: lane-line skeletons become polylines (skan). Dashes are grouped by DBSCAN on segment endpoints with a direction constraint. Crosswalks become oriented rectangles, and stop lines become segments.
2. Lane model: lane centerlines run halfway between adjacent boundaries inside L0. Lane count and width are sampled per cross-section every 5 m. Direction comes from arrows and the national traffic side. Junction connectivity comes from the Track A graph plus arrow semantics, with legal-turn defaults. Stretch goal: learned lane graphs (Büchner et al., CVPR 2023, UrbanLaneGraph).
3. Export: a GeoPackage with one layer per feature; OpenDRIVE via scenariogeneration (lanes, widths, road marks per boundary); Lanelet2 optional. The OpenDRIVE file must load in esmini or CARLA standalone mode and convert with `netconvert --opendrive-files`.

## 8. Evaluation and statistics

Track A metrics:

- Pixel IoU against human centerlines rasterized at the training width, comparable to the paper. Check Singh et al. (2018) for their rasterization and report both versions if they differ.
- Relaxed completeness, correctness, and quality (Wiedemann et al., 1998) on centerlines with a 2 m tolerance.
- clDice score.
- APLS with the vendored CosmiQ implementation. Unit tests: identical graphs give 1.0, and an empty proposal gives 0.
- Runtime per km², parameter count, and peak memory.

Track B metrics: per-layer pixel IoU and F1; lane-line F1 at 1 px and 3 px tolerance; instance F1 at IoU ≥ 0.5 for crosswalks, stop lines, and arrows; and for E-B6, lane count accuracy, lane width MAE, carriageway width MAE, crosswalk centroid error, and stop-line position error.

Protocol:

- Three seeds per configuration, reported as mean and SD.
- Equal compute per run: same optimizer steps, batch size, and crop size.
- Paired comparisons: average each tile's metric over seeds, then apply the Wilcoxon signed-rank test across tiles (`scipy.stats.wilcoxon`) with Holm correction (`statsmodels.stats.multitest.multipletests`). Report the matched-pairs rank-biserial correlation as effect size.
- 95% CIs: compute block-level means, then bootstrap over spatial blocks with `scipy.stats.bootstrap` (10,000 resamples).
- The test split is evaluated once per final configuration.

## 9. Experiment matrix

| ID | Experiment | Runs |
|---|---|---|
| E-A1 | Reproduction table: OSM-trained B0 under LOCO (train on the other SpaceNet 3 cities plus SpaceNet 5, test on the held-out city) vs DeepGlobe-trained B0; both also tested on Massachusetts | (4 + 1) x 3 seeds = 15 |
| E-A2 | Encoder pilot (M1) plus the BatchNorm fidelity check | 5 x 1 |
| E-A3 | Ablation on the spatial-block split: B0, F, B0 + Mi, and F minus Mi for M1 to M6; M7 evaluated on saved predictions | 14 x 3 = 42; lite protocol 30 (add-one-in with one seed) |
| E-A4 | Label quantity (10, 30, 100% of tiles) and tile-filter threshold (0, 10, 25, 50) | 7 x 1 |
| E-A5 | Fine-tune F with 1, 5, 10% human labels | 3 x 3 |
| E-A6 | Missing-road recovery | Inference only |
| E-B1 | Layered vs flat head, each with real-only and synthetic plus real data | 4 x 3 |
| E-B2 | Data regime: real-only, synthetic-only, synthetic then real, mixed batches | 4 x 3, sharing runs with E-B1 |
| E-B3 | Synthetic realism, leave one out: textures, occluders and shadows, sensor model, wear | 4 x 1 |
| E-B4 | GSD sweep: 8, 15, 30 cm | 3 x 3 |
| E-B5 | SAM 3 zero-shot | Inference only |
| E-B6 | Lane-level geometry: OSM to netconvert vs Track A graph plus OSM tags vs Track B layers to lane model to OpenDRIVE | Inference only |

Compute: `orx env --benchmark` in Phase 0 measures training images per second for B0 and for the largest M1 encoder. Agree on a GPU-hour budget with the user, then set the step count so the matrix fits. Switch to the lite protocol if needed and state this in the report. Without a CUDA GPU, run only `smoke`, a reduced E-A1, and a reduced E-A3, and report the limitation.

## 10. Phases and acceptance criteria

Phase 0: scaffold and environment

- [ ] Repository layout, `pyproject.toml`, `uv.lock`, LICENSE (Apache-2.0), CITATION.cff, CLAUDE.md with the rules from Sections 0 and 4.
- [ ] `orx env --benchmark` reports device, memory, and throughput.
- [ ] `orx smoke` trains and evaluates on a few synthetic tiles on CPU in under 5 minutes.
- [ ] CI passes on Ubuntu, Windows, and macOS.

Phase 1: Track A data

- [ ] SpaceNet 3, SpaceNet 5, OSM in two snapshots, DeepGlobe, and Massachusetts downloaded, with a SHA-256 manifest.
- [ ] Labels, tile filter, and splits complete; QA mosaic of 24 random tiles with labels overlaid.
- [ ] Data card with counts, licenses, imagery dates, and the noise table.

Phase 2: reproduction

- [ ] E-A1 complete, compared with the paper's table, H1 tested, and all deviations listed (data scale, crop size, imagery source, label dates).

Phase 3: modernization and ablation

- [ ] Preregistration committed before the runs.
- [ ] E-A2 to E-A5 complete with tables, statistics, and figures: metric bars with CIs, a qualitative grid of 8 tiles, and failure cases.

Phase 4: graphs and missing roads

- [ ] APLS for B0 and F, GeoPackage outputs, and E-A6 complete.

Phase 5: Track B

- [ ] Dutch imagery and labels downloaded; shift analysis complete.
- [ ] Synthetic generator with unit tests and a gallery of 16 scenes with their layers.
- [ ] Gold test set annotated by the user; agreement reported.
- [ ] E-B1 to E-B6 complete; the OpenDRIVE export loads and converts.

Phase 6: report and release

- [ ] README with quickstart, results, licenses, and limitations.
- [ ] `docs/report.md` in paper format (abstract of at most 150 words, at most 12,000 words), checked with mechcheck.
- [ ] Model and data cards. The default released weights are trained only on commercially usable data. Weights derived from DINOv3 carry the DINOv3 License.
- [ ] After user confirmation: `gh repo create <name> --public --source . --push`, add topics, and archive the release on Zenodo for a DOI.

## 11. Risks and mitigations

| Risk | Mitigation |
|---|---|
| SpaceNet imagery (about 2015 to 2017) predates current OSM | M4 date-matched Overpass queries; quantified in the noise table |
| Data scale is small compared with Meta's 1.8 million tiles | Interpret relative effects; document scale; the pipeline accepts more imagery |
| Width ambiguity in evaluation labels | Report width-free metrics (APLS, relaxed F1) next to IoU |
| Gated or restrictive licenses (DINOv3, SAM 3) | Fallbacks (DINOv2, no SAM baseline); flag for legal review before commercial use |
| Few real marking labels | RWS markings, BGT surfaces, gold set, synthetic pretraining |
| Label misregistration in Track B | Per-tile shift estimation and correction |
| Geospatial installs on Windows | pip wheels only; no system GDAL |

## 12. Licensing

Code: Apache-2.0. SpaceNet: CC BY-SA 4.0, and derived label rasters share alike. OSM and Overture: ODbL, attribution "© OpenStreetMap contributors", and derived databases remain ODbL. PDOK imagery: CC BY 4.0. BGT and RWS: CC0 (verify). DeepGlobe, Massachusetts, SkyScapes, and Argoverse 2 are limited to research or non-commercial use. They are not redistributed, and weights trained on them inherit the restriction. DINOv3 License: commercial use is permitted, with publication acknowledgment, trade-control end-use limits, and indemnification of Meta.

## 13. References

- Azimi, S. M., et al. (2019). SkyScapes: Fine-grained semantic understanding of aerial scenes. ICCV.
- Bastani, F., et al. (2023). SatlasPretrain: A large-scale dataset for remote sensing image understanding. ICCV.
- Bonafilia, D., Yang, D., Gill, J., Basu, S. (2019). Building high resolution maps for humanitarian aid and development with weakly- and semi-supervised learning. CVPR Workshops. https://openaccess.thecvf.com/content_CVPRW_2019/papers/cv4gc/Bonafilia_Building_High_Resolution_Maps_for_Humanitarian_Aid_and_Development_with_CVPRW_2019_paper.pdf
- Büchner, M., et al. (2023). Learning and aggregating lane graphs for urban automated driving. CVPR.
- Carion, N., et al. (2025). SAM 3: Segment anything with concepts. arXiv:2511.16719.
- Demir, I., et al. (2018). DeepGlobe 2018: A challenge to parse the Earth through satellite images. CVPR Workshops.
- Hetang, C., et al. (2024). Segment anything model for road network graph extraction. CVPR Workshops.
- Kirchhoff, Y., et al. (2024). Skeleton recall loss for connectivity conserving and resource efficient segmentation of thin tubular structures. ECCV.
- Meta AI (2019). Mapping roads through deep learning and weakly supervised training. https://ai.meta.com/blog/mapping-roads-through-deep-learning-and-weakly-supervised-training/
- Mnih, V. (2013). Machine learning for aerial image labeling. PhD thesis, University of Toronto.
- Mnih, V., Hinton, G. E. (2012). Learning to label aerial images from noisy data. ICML.
- Shit, S., et al. (2021). clDice: A novel topology-preserving loss function for tubular structure segmentation. CVPR.
- Siméoni, O., et al. (2025). DINOv3. arXiv:2508.10104.
- Singh, S., et al. (2018). Self-supervised feature learning for semantic segmentation of overhead imagery. BMVC.
- Van Etten, A., Lindenbaum, D., Bacastow, T. M. (2018). SpaceNet: A remote sensing dataset and challenge series. arXiv:1807.01232.
- Van Etten, A. (2020). City-scale road extraction from satellite imagery v2: Road speeds and travel times. WACV.
- Wiedemann, C., Heipke, C., Mayer, H., Jamet, O. (1998). Empirical evaluation of automatically extracted road axes. In Empirical Evaluation Techniques in Computer Vision, IEEE.
- Wilson, B., et al. (2021). Argoverse 2: Next generation datasets for self-driving perception and forecasting. NeurIPS Datasets and Benchmarks.
- Zhou, L., Zhang, C., Wu, M. (2018). D-LinkNet: LinkNet with pretrained encoder and dilated convolution for high resolution satellite imagery road extraction. CVPR Workshops, 182 to 186.
- arXiv:2410.05717 (2024). Benchmark of twelve segmentation models for lane-marking extraction from aerial imagery.

## 14. Kickoff prompt


Create CLAUDE.md from Sections 0 and 4. Run Phase 0. Then report the `orx env --benchmark` output and ask me for the compute budget and for every stop-and-ask item in Section 0 before you start Phase 1.
