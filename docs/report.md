# Report

This report gives the results of the experiments in `docs/plan.md`. `orx report --matrix <name>` fills the marked tables from `results/<name>/`. The per-run outputs are in `results/runs/`.

## E-A1: reproduction

The design, the outcomes, and the analysis plan are in `docs/preregistration.md`. OpenStreetMap (OSM) road labels of five SpaceNet areas of interest (AOIs) train the OSM arm. Each of its four leave-one-city-out (LOCO) configurations holds out one SpaceNet 3 city. The DeepGlobe arm trains on the human road masks of DeepGlobe tiles. The paper values come from Bonafilia et al. (2019). DeepGlobe results appear as metrics only, and no figure shows DeepGlobe imagery or masks.

### Summary

H1 is not supported. The OSM arm reaches a higher tile IoU than the DeepGlobe arm on Vegas. The DeepGlobe arm reaches a higher tile IoU on Paris, Shanghai, Khartoum, and Massachusetts, which contradicts H1 on these four targets. The Holm-adjusted p is below .001 on all five targets. In pooled IoU, the ordering of the two arms matches Bonafilia et al. (2019) on Vegas only. Our OSM arm stays below the paper on all six targets. Our DeepGlobe arm exceeds the paper on all five targets with a paper value.

### Runs

All 15 runs trained for 20,000 steps, and all 54 evaluations completed. Every test tile has a defined IoU in both arms, so no tile was dropped. Runs with the same seed are not bit-identical: a stopped DeepGlobe run and its repeat reached a validation IoU of 0.474 and 0.457 after 1,000 steps. `docs/progress.md` gives the commands and the problems found during the batch. The per-run outputs are in `results/runs/`, and the analysis tables are in `results/e_a1/`.

### Pooled IoU

<!-- table: e_a1: pooled IoU -->
| Target | OSM paper | OSM ours | OSM runs | DeepGlobe paper | DeepGlobe ours | DeepGlobe runs | Same order as paper |
|---|---|---|---|---|---|---|---|
| Vegas | 0.425 | 0.249 ± 0.012 | 3 | 0.172 | 0.206 ± 0.007 | 3 | yes |
| Paris | 0.324 | 0.266 ± 0.014 | 3 | 0.161 | 0.300 ± 0.010 | 3 | no |
| Shanghai | 0.249 | 0.178 ± 0.006 | 3 | 0.171 | 0.236 ± 0.004 | 3 | no |
| Khartoum | 0.312 | 0.186 ± 0.017 | 3 | 0.184 | 0.257 ± 0.001 | 3 | no |
| Massachusetts | 0.464 | 0.359 ± 0.043 | 12 | 0.399 | 0.499 ± 0.023 | 3 | no |
| DeepGlobe | 0.565 | 0.190 ± 0.068 | 12 |  | 0.601 ± 0.001 | 3 |  |
<!-- /table -->

Our OSM arm stays below the paper by 0.058 (Paris) to 0.176 (Vegas) on the SpaceNet cities, by 0.105 on Massachusetts, and by 0.375 on the DeepGlobe test split. Our DeepGlobe arm exceeds the paper by 0.034 (Vegas) to 0.139 (Paris) on the SpaceNet cities and by 0.100 on Massachusetts. On its own test split, the DeepGlobe arm reaches 0.601, which is the in-domain reference. The OSM arm reaches 0.190 there. The OSM model of the paper reached 0.565 on the DeepGlobe validation set. Our DeepGlobe test split comes from the original training tiles (deviation 7).

### Paired tests of H1

<!-- table: e_a1: paired tests -->
| Comparison | Target | Pairs | Blocks | Mean difference [95% CI] | Median difference | W | p (Holm) | r | Supported |
|---|---|---|---|---|---|---|---|---|---|
| OSM vs DeepGlobe | Vegas | 939 | 219 | 0.043 [0.040, 0.046] | 0.048 | 33106 | < .001 | 0.85 | yes |
| OSM vs DeepGlobe | Paris | 235 | 78 | -0.060 [-0.078, -0.044] | -0.032 | 4044 | < .001 | -0.65 | no |
| OSM vs DeepGlobe | Shanghai | 997 | 233 | -0.091 [-0.105, -0.078] | -0.071 | 79633 | < .001 | -0.67 | no |
| OSM vs DeepGlobe | Khartoum | 248 | 78 | -0.072 [-0.093, -0.052] | -0.073 | 5207 | < .001 | -0.65 | no |
| OSM vs DeepGlobe | Massachusetts | 49 | 49 | -0.166 [-0.194, -0.144] | -0.144 | 1 | < .001 | -1.00 | no |
<!-- /table -->

H1 holds on Vegas with a mean tile IoU difference of 0.043 (95% CI [0.040, 0.046], r = 0.85). The DeepGlobe arm leads on Paris by 0.060 (r = -0.65), on Shanghai by 0.091 (r = -0.67), on Khartoum by 0.072 (r = -0.65), and on Massachusetts by 0.166 (r = -1.00). On Massachusetts, the DeepGlobe arm reaches the higher tile IoU on 48 of the 49 tiles. The CIs come from BCa bootstraps that resample whole blocks. Each resample takes the mean over its tiles.

### Secondary metrics

<!-- table: e_a1: secondary metrics -->
| Group | Target | Mean tile IoU | Pixel precision | Pixel recall | Completeness | Correctness | Quality | clDice | Predicted width (px) | Label width (px) |
|---|---|---|---|---|---|---|---|---|---|---|
| OSM | Vegas | 0.246 ± 0.013 | 0.308 ± 0.011 | 0.567 ± 0.057 | 0.426 ± 0.057 | 0.612 ± 0.025 | 0.332 ± 0.040 | 0.520 ± 0.035 | 13.903 ± 0.061 | 5.122 ± 0.000 |
| OSM | Paris | 0.171 ± 0.008 | 0.445 ± 0.010 | 0.397 ± 0.027 | 0.380 ± 0.023 | 0.747 ± 0.036 | 0.330 ± 0.024 | 0.495 ± 0.029 | 10.188 ± 0.245 | 5.612 ± 0.000 |
| OSM | Shanghai | 0.150 ± 0.009 | 0.343 ± 0.028 | 0.272 ± 0.029 | 0.255 ± 0.020 | 0.580 ± 0.029 | 0.211 ± 0.012 | 0.354 ± 0.014 | 10.128 ± 0.959 | 5.412 ± 0.000 |
| OSM | Khartoum | 0.165 ± 0.016 | 0.451 ± 0.028 | 0.243 ± 0.036 | 0.236 ± 0.030 | 0.727 ± 0.038 | 0.210 ± 0.022 | 0.357 ± 0.031 | 8.846 ± 0.413 | 5.124 ± 0.000 |
| OSM | Massachusetts | 0.313 ± 0.052 | 0.647 ± 0.062 | 0.458 ± 0.090 | 0.437 ± 0.076 | 0.658 ± 0.053 | 0.349 ± 0.048 | 0.626 ± 0.057 | 12.881 ± 1.758 | 11.734 ± 0.000 |
| OSM | DeepGlobe | 0.141 ± 0.066 | 0.800 ± 0.052 | 0.203 ± 0.081 | 0.190 ± 0.064 | 0.724 ± 0.043 | 0.168 ± 0.055 | 0.327 ± 0.097 | 10.481 ± 1.365 | 10.265 ± 0.000 |
| DeepGlobe | Vegas | 0.203 ± 0.009 | 0.233 ± 0.004 | 0.640 ± 0.038 | 0.499 ± 0.025 | 0.650 ± 0.016 | 0.392 ± 0.021 | 0.587 ± 0.027 | 18.468 ± 0.717 | 5.122 ± 0.000 |
| DeepGlobe | Paris | 0.232 ± 0.010 | 0.354 ± 0.016 | 0.666 ± 0.027 | 0.581 ± 0.020 | 0.733 ± 0.028 | 0.478 ± 0.013 | 0.654 ± 0.009 | 13.441 ± 0.360 | 5.612 ± 0.000 |
| DeepGlobe | Shanghai | 0.241 ± 0.004 | 0.313 ± 0.003 | 0.491 ± 0.018 | 0.425 ± 0.014 | 0.681 ± 0.010 | 0.350 ± 0.008 | 0.544 ± 0.011 | 13.917 ± 0.601 | 5.412 ± 0.000 |
| DeepGlobe | Khartoum | 0.236 ± 0.005 | 0.317 ± 0.011 | 0.579 ± 0.036 | 0.471 ± 0.013 | 0.675 ± 0.011 | 0.381 ± 0.008 | 0.576 ± 0.015 | 13.679 ± 0.818 | 5.124 ± 0.000 |
| DeepGlobe | Massachusetts | 0.479 ± 0.044 | 0.620 ± 0.013 | 0.719 ± 0.031 | 0.679 ± 0.036 | 0.736 ± 0.006 | 0.543 ± 0.025 | 0.799 ± 0.019 | 14.986 ± 0.421 | 11.734 ± 0.000 |
| DeepGlobe | DeepGlobe | 0.584 ± 0.004 | 0.754 ± 0.004 | 0.747 ± 0.005 | 0.766 ± 0.012 | 0.801 ± 0.001 | 0.642 ± 0.008 | 0.816 ± 0.003 | 10.771 ± 0.165 | 10.265 ± 0.000 |
<!-- /table -->

### Exploratory analysis

Pixel precision, pixel recall, and the two widths entered the report after the results were known. They are exploratory. A width is the number of road pixels per skeleton pixel at 0.6 m.

The skeleton metrics favor the DeepGlobe arm on all five test targets. The DeepGlobe arm has the higher completeness, quality, and clDice on Vegas, Paris, Shanghai, Khartoum, and Massachusetts. On Vegas, it also has the higher correctness (0.650 against 0.612). The OSM advantage on Vegas appears only in the pixel metrics. There, the OSM arm has the higher pixel precision (0.308 against 0.233), and the DeepGlobe arm has the higher pixel recall (0.640 against 0.567).

Both arms predict wider roads than the test labels. The SpaceNet labels measure 5.1 to 5.6 px. The OSM arm predicts 8.8 to 13.9 px on the SpaceNet cities, although it trained on 5 px lines. The DeepGlobe arm predicts 13.4 to 18.5 px. The DeepGlobe arm predicts the wider roads on every target. Both arms predict their widest roads on Vegas, and there the pixel metrics favor the narrower OSM predictions.

Each OSM configuration trains on 350 to 438 km² of valid imagery. The DeepGlobe arm trains on 1,305 km², three to four times as much. In the paper, the OSM model trained on about 1.8 million tiles of 2048 px. This is about 1,150 times the pixel count of the 6,226 DeepGlobe training tiles.

### Deviations

The deviations from Bonafilia et al. (2019) follow `docs/preregistration.md`.

1. Data scale: each LOCO configuration trains on 2,799 to 3,488 chips of at most 760 px. Meta trained on about 1.8 million tiles of 2048 px.
2. Crop size: 512 px. Meta used 1024 px crops.
3. Imagery source: SpaceNet WorldView-3 chips with a per-chip 2nd to 98th percentile stretch to 8 bit, resampled to 0.6 m. Meta used zoom 15 tiles rendered at 2048 px, about 0.6 m at the equator.
4. Label dates: the OSM labels come from 2026-12-05. The imagery dates from 2015-04-13 (Khartoum) to 2018-02-13 (Moscow).
5. Training geography: five SpaceNet AOIs. Meta trained on OSM worldwide.
6. Test labels: SpaceNet centerlines rasterized as 3 m lines. The paper followed Singh et al. (2018), whose line width is unverified (Phase 1 open issue 2 in `docs/progress.md`).
7. DeepGlobe: the DeepGlobe arm trains on 80% of the labeled tiles, and the DeepGlobe test split comes from the original training set.
8. Compute: both arms train for 20,000 steps of batch 8.
9. Massachusetts: the OSM arm averages the 12 runs of four LOCO configurations. The paper evaluated one OSM model. The Massachusetts labels are 5 to 7 m wide, and the OSM training labels are 3 m wide (`docs/data_card.md`).

The batch deviated from the preregistered protocol in three points.

1. The DeepGlobe run of seed 0 was stopped at step 1,599, because slow data loading left the GPU idle. It was repeated from step 0 with the same seed after the fix. The preregistration allows a repeat only after a software failure.
2. The Massachusetts evaluation of the Paris-held-out run of seed 1 failed with a GPU out-of-memory error. It ran again in a new process with the same checkpoint.
3. The four SpaceNet runs of seed 0 ran at commit 9a8fd7c, and the other 11 runs ran at commit cdba1f8. Both commits read identical arrays from 839 of 839 sampled rasters.

## Phase 3: modernization and ablation

The designs, hypotheses, and analysis plans of E-A2 to E-A5 are in `docs/preregistration.md`, committed before the first Phase 3 run. Every run trains on the spatial block split of the six SpaceNet AOIs. The test chips carry the SpaceNet human labels. The chip metrics are IoU, relaxed F1, clDice, and the Average Path Length Similarity (APLS). Chip metrics are averaged over the seeds of a configuration. Each CI is a BCa bootstrap over zoom 15 blocks with 10,000 resamples. Figures show SpaceNet imagery under the Creative Commons Attribution-ShareAlike 4.0 International license.

### Summary

Self-training (M5) is the only component that improves on B0, and B0+M5 is the final model. H2d is supported. B0+M5 raises completeness by 0.036 [0.031, 0.041], and its correctness rises by 0.044 [0.035, 0.053], which passes the non-inferiority check. B0+M5 also reaches a higher test APLS than B0 with every seed: 0.330 to 0.339 against 0.296 to 0.308.

H2a, H2b, H2c, and H2e are not supported. The remote sensing (RS) encoder Satlas (B0+RS) lowers APLS by 0.034 [-0.043, -0.026], and its IoU does not differ from B0 by the Wilcoxon test. The topology loss (B0+M2) lowers APLS by 0.018 [-0.025, -0.011]. The noise-aware targets (B0+M3) and the date-matched labels (B0+M4) lower IoU by 0.044 and 0.051 and relaxed F1 by 0.016 and 0.076. The training recipe (B0+M6) raises IoU by 0.005, relaxed F1 by 0.012, and clDice by 0.019. Its APLS does not differ from B0 (Holm p = .116, r = -0.08), so H2e fails on one of its four metrics.

No encoder of the E-A2 pilot reached the validation APLS of the ResNet-34 in B0 (0.314). ConvNeXt-T came closest at 0.311 and became M1. With seed 0, DINOv2 and DINOv3 lowered test APLS by 0.095 and 0.105. Over three seeds, B0+M1 lowers IoU by 0.010 and APLS by 0.035 in the exploratory tests. With seed 0 alone, its APLS difference was -0.001 [-0.009, 0.008]. B0 with BatchNorm in place of GroupNorm lowered test IoU by 0.006 [-0.011, -0.002] and APLS by 0.009 [-0.016, -0.003] with seed 0.

Graph post-processing (M7) raises test APLS by 0.017 [0.015, 0.019] for B0 and by 0.012 [0.011, 0.014] for B0+M5 in the exploratory tests. Both configurations chose the smallest spur length, the largest gap, and the largest angle of the preregistered grid.

Fewer training labels lower every test metric in E-A4. With 10% and 30% of the training blocks, APLS falls by 0.085 and 0.053. The tile filter threshold of 25 ways in B0 gives the highest test APLS among the thresholds of 0, 10, 25, and 50 ways. B0 reaches a test APLS between 0.296 and 0.308 over its three seeds, a range of 0.012. The APLS differences of the other thresholds lie between 0.009 and 0.021, so one seed per arm does not separate them from the variation between seeds. The APLS differences of the block subsets are more than four times this range.

Fine-tuning on few human labels raises every test metric of B0+M5 in E-A5. With the human labels of 1% of the training chips (48 chips), IoU rises by 0.073 [0.065, 0.081] and APLS by 0.053 [0.040, 0.067]. With 5% and 10%, IoU rises by 0.085 and 0.092, and APLS rises by 0.056 and 0.060. All six Holm-adjusted p are below .001, with r between 0.45 and 0.93. The 1% subset gives 79% of the IoU gain and 88% of the APLS gain of the 10% subset. Fine-tuning narrows the predicted roads on the test chips from 12.1 px to between 6.9 and 7.1 px. Per AOI, APLS rises most in Shanghai, from 0.171 to at least 0.328, and in Moscow, from 0.233 to at least 0.311. It falls in Vegas and Khartoum with every fraction.

Phase 3 used 24.77 of its 110 GPU-hours, and M7 used 0.87 CPU hours (see Compute).

### E-A2: encoder pilot and BatchNorm check

E-A2 trains one seed of B0, of B0 with BatchNorm, and of B0 with each M1 candidate. Its results are descriptive.

#### Selection of M1

<!-- table: e_a2: selection -->
| Selection | Candidate | Runs | Validation value | Baseline | Baseline value | Chosen | Above baseline |
|---|---|---|---|---|---|---|---|
| M1 | B0+ConvNeXt-T | 1 | 0.311 | B0 | 0.314 | yes | no |
| M1 | B0+Satlas | 1 | 0.275 | B0 | 0.314 |  | no |
| M1 | B0+DINOv2 | 1 | 0.213 | B0 | 0.314 |  | no |
| M1 | B0+DINOv3 | 1 | 0.201 | B0 | 0.314 |  | no |
<!-- /table -->

#### Test chip metrics

<!-- table: e_a2: chip metrics -->
| Arm | Runs | IoU | Relaxed F1 | clDice | APLS |
|---|---|---|---|---|---|
| B0 | 1 | 0.239 [0.220, 0.260] | 0.433 [0.399, 0.469] | 0.415 [0.384, 0.449] | 0.301 [0.266, 0.341] |
| B0 BatchNorm | 1 | 0.237 [0.219, 0.258] | 0.434 [0.400, 0.470] | 0.414 [0.383, 0.447] | 0.292 [0.257, 0.331] |
| B0+ConvNeXt-T | 1 | 0.241 [0.222, 0.260] | 0.430 [0.397, 0.465] | 0.423 [0.393, 0.455] | 0.300 [0.267, 0.338] |
| B0+Satlas | 1 | 0.248 [0.231, 0.267] | 0.456 [0.425, 0.491] | 0.449 [0.421, 0.480] | 0.270 [0.238, 0.308] |
| B0+DINOv2 | 1 | 0.225 [0.206, 0.245] | 0.405 [0.372, 0.443] | 0.395 [0.365, 0.429] | 0.206 [0.178, 0.241] |
| B0+DINOv3 | 1 | 0.218 [0.201, 0.235] | 0.387 [0.355, 0.421] | 0.393 [0.364, 0.422] | 0.196 [0.173, 0.223] |
<!-- /table -->

#### Differences from B0 on the test chips

<!-- table: e_a2: differences -->
| Comparison | Metric | Pairs | Mean difference [95% CI] |
|---|---|---|---|
| B0 BatchNorm vs B0 | IoU | 882 | -0.006 [-0.011, -0.002] |
| B0 BatchNorm vs B0 | Relaxed F1 | 882 | -0.006 [-0.014, 0.003] |
| B0 BatchNorm vs B0 | clDice | 882 | -0.008 [-0.016, 0.001] |
| B0 BatchNorm vs B0 | APLS | 881 | -0.009 [-0.016, -0.003] |
| B0+ConvNeXt-T vs B0 | IoU | 884 | 0.002 [-0.003, 0.007] |
| B0+ConvNeXt-T vs B0 | Relaxed F1 | 884 | -0.004 [-0.013, 0.007] |
| B0+ConvNeXt-T vs B0 | clDice | 884 | 0.008 [-0.001, 0.017] |
| B0+ConvNeXt-T vs B0 | APLS | 881 | -0.001 [-0.009, 0.008] |
| B0+Satlas vs B0 | IoU | 884 | 0.007 [0.002, 0.012] |
| B0+Satlas vs B0 | Relaxed F1 | 884 | 0.020 [0.010, 0.031] |
| B0+Satlas vs B0 | clDice | 884 | 0.030 [0.021, 0.041] |
| B0+Satlas vs B0 | APLS | 881 | -0.031 [-0.040, -0.021] |
| B0+DINOv2 vs B0 | IoU | 881 | -0.019 [-0.024, -0.014] |
| B0+DINOv2 vs B0 | Relaxed F1 | 881 | -0.035 [-0.045, -0.024] |
| B0+DINOv2 vs B0 | clDice | 881 | -0.027 [-0.036, -0.017] |
| B0+DINOv2 vs B0 | APLS | 881 | -0.095 [-0.108, -0.083] |
| B0+DINOv3 vs B0 | IoU | 881 | -0.026 [-0.034, -0.019] |
| B0+DINOv3 vs B0 | Relaxed F1 | 881 | -0.053 [-0.065, -0.041] |
| B0+DINOv3 vs B0 | clDice | 881 | -0.030 [-0.042, -0.018] |
| B0+DINOv3 vs B0 | APLS | 881 | -0.105 [-0.123, -0.088] |
<!-- /table -->

#### Pooled metrics

<!-- table: e_a2: pooled metrics -->
| Arm | Target | Runs | IoU | Completeness | Correctness | Relaxed F1 | Quality | clDice | Mean APLS | Width (px) |
|---|---|---|---|---|---|---|---|---|---|---|
| B0 | val | 1 | 0.285 | 0.439 | 0.661 | 0.527 | 0.356 | 0.521 | 0.314 | 9.620 |
| B0 | test | 1 | 0.282 | 0.441 | 0.678 | 0.534 | 0.363 | 0.523 | 0.301 | 9.210 |
| B0 BatchNorm | val | 1 | 0.278 | 0.423 | 0.658 | 0.515 | 0.344 | 0.510 | 0.301 | 9.798 |
| B0 BatchNorm | test | 1 | 0.280 | 0.434 | 0.682 | 0.530 | 0.358 | 0.519 | 0.292 | 9.399 |
| B0+ConvNeXt-T | val | 1 | 0.281 | 0.434 | 0.644 | 0.519 | 0.349 | 0.524 | 0.311 | 10.309 |
| B0+ConvNeXt-T | test | 1 | 0.279 | 0.434 | 0.660 | 0.523 | 0.353 | 0.524 | 0.300 | 9.935 |
| B0+Satlas | val | 1 | 0.280 | 0.429 | 0.673 | 0.524 | 0.352 | 0.533 | 0.275 | 10.902 |
| B0+Satlas | test | 1 | 0.281 | 0.442 | 0.688 | 0.539 | 0.366 | 0.539 | 0.270 | 10.463 |
| B0+DINOv2 | val | 1 | 0.267 | 0.371 | 0.724 | 0.491 | 0.320 | 0.498 | 0.213 | 10.079 |
| B0+DINOv2 | test | 1 | 0.268 | 0.383 | 0.735 | 0.504 | 0.332 | 0.501 | 0.206 | 9.623 |
| B0+DINOv3 | val | 1 | 0.259 | 0.358 | 0.664 | 0.466 | 0.299 | 0.498 | 0.201 | 12.297 |
| B0+DINOv3 | test | 1 | 0.256 | 0.362 | 0.680 | 0.472 | 0.304 | 0.496 | 0.196 | 11.756 |
<!-- /table -->

#### Test chip metrics per AOI

<!-- table: e_a2: per AOI -->
| Arm | AOI | Chips | IoU | Relaxed F1 | APLS |
|---|---|---|---|---|---|
| B0 | Khartoum | 50 | 0.334 | 0.616 | 0.400 |
| B0 | Moscow | 272 | 0.163 | 0.298 | 0.201 |
| B0 | Mumbai | 197 | 0.149 | 0.257 | 0.114 |
| B0 | Paris | 48 | 0.205 | 0.379 | 0.260 |
| B0 | Shanghai | 213 | 0.176 | 0.336 | 0.138 |
| B0 | Vegas | 187 | 0.467 | 0.825 | 0.735 |
| B0 BatchNorm | Khartoum | 50 | 0.338 | 0.627 | 0.382 |
| B0 BatchNorm | Moscow | 272 | 0.155 | 0.285 | 0.183 |
| B0 BatchNorm | Mumbai | 197 | 0.172 | 0.287 | 0.127 |
| B0 BatchNorm | Paris | 48 | 0.209 | 0.395 | 0.263 |
| B0 BatchNorm | Shanghai | 213 | 0.169 | 0.334 | 0.129 |
| B0 BatchNorm | Vegas | 187 | 0.452 | 0.809 | 0.720 |
| B0+ConvNeXt-T | Khartoum | 50 | 0.342 | 0.615 | 0.414 |
| B0+ConvNeXt-T | Moscow | 272 | 0.165 | 0.293 | 0.198 |
| B0+ConvNeXt-T | Mumbai | 197 | 0.182 | 0.301 | 0.163 |
| B0+ConvNeXt-T | Paris | 48 | 0.245 | 0.457 | 0.311 |
| B0+ConvNeXt-T | Shanghai | 213 | 0.159 | 0.292 | 0.127 |
| B0+ConvNeXt-T | Vegas | 187 | 0.455 | 0.815 | 0.696 |
| B0+Satlas | Khartoum | 50 | 0.326 | 0.605 | 0.334 |
| B0+Satlas | Moscow | 272 | 0.162 | 0.303 | 0.158 |
| B0+Satlas | Mumbai | 197 | 0.179 | 0.298 | 0.098 |
| B0+Satlas | Paris | 48 | 0.252 | 0.484 | 0.296 |
| B0+Satlas | Shanghai | 213 | 0.199 | 0.384 | 0.137 |
| B0+Satlas | Vegas | 187 | 0.452 | 0.814 | 0.670 |
| B0+DINOv2 | Khartoum | 50 | 0.301 | 0.558 | 0.254 |
| B0+DINOv2 | Moscow | 272 | 0.137 | 0.241 | 0.099 |
| B0+DINOv2 | Mumbai | 197 | 0.159 | 0.259 | 0.082 |
| B0+DINOv2 | Paris | 48 | 0.210 | 0.391 | 0.213 |
| B0+DINOv2 | Shanghai | 213 | 0.163 | 0.316 | 0.083 |
| B0+DINOv2 | Vegas | 187 | 0.443 | 0.795 | 0.563 |
| B0+DINOv3 | Khartoum | 50 | 0.279 | 0.497 | 0.201 |
| B0+DINOv3 | Moscow | 272 | 0.162 | 0.277 | 0.129 |
| B0+DINOv3 | Mumbai | 197 | 0.185 | 0.257 | 0.120 |
| B0+DINOv3 | Paris | 48 | 0.228 | 0.438 | 0.271 |
| B0+DINOv3 | Shanghai | 213 | 0.131 | 0.247 | 0.069 |
| B0+DINOv3 | Vegas | 187 | 0.396 | 0.745 | 0.462 |
<!-- /table -->

### E-A3: ablation

M1 is ConvNeXt-T. No component reached a higher seed 0 validation APLS than B0, so the full model F is B0 and F+M5 is B0+M5. Satlas is the RS encoder with the higher validation APLS, and B0+RS uses it. Every arm runs three seeds.

#### Selection of the final model

<!-- table: e_a3: selection -->
| Selection | Candidate | Runs | Validation value | Baseline | Baseline value | Chosen | Above baseline |
|---|---|---|---|---|---|---|---|
| final | B0+M5 | 3 | 0.351 | B0 | 0.317 | yes | yes |
<!-- /table -->

#### Test chip metrics

<!-- table: e_a3: chip metrics -->
| Arm | Runs | IoU | Relaxed F1 | clDice | APLS |
|---|---|---|---|---|---|
| B0 | 3 | 0.233 [0.215, 0.254] | 0.426 [0.392, 0.463] | 0.412 [0.381, 0.446] | 0.302 [0.267, 0.342] |
| B0+M1 | 3 | 0.224 [0.206, 0.244] | 0.413 [0.380, 0.449] | 0.397 [0.367, 0.430] | 0.266 [0.233, 0.305] |
| B0+RS | 3 | 0.242 [0.224, 0.261] | 0.444 [0.411, 0.478] | 0.436 [0.407, 0.468] | 0.267 [0.235, 0.305] |
| B0+M2 | 3 | 0.241 [0.224, 0.261] | 0.441 [0.410, 0.475] | 0.428 [0.399, 0.459] | 0.283 [0.252, 0.321] |
| B0+M3 | 3 | 0.193 [0.182, 0.205] | 0.416 [0.385, 0.451] | 0.437 [0.408, 0.469] | 0.263 [0.234, 0.296] |
| B0+M4 | 3 | 0.186 [0.172, 0.203] | 0.355 [0.326, 0.386] | 0.350 [0.323, 0.380] | 0.201 [0.175, 0.232] |
| B0+M5 | 3 | 0.249 [0.232, 0.267] | 0.472 [0.439, 0.506] | 0.472 [0.442, 0.503] | 0.334 [0.300, 0.372] |
| B0+M6 | 3 | 0.245 [0.225, 0.266] | 0.447 [0.413, 0.484] | 0.440 [0.407, 0.474] | 0.297 [0.262, 0.338] |
<!-- /table -->

#### Hypothesis tests

<!-- table: e_a3: tests -->
| Hypothesis | Comparison | Metric | Check | Pairs | Dropped | Mean difference [95% CI] | Median difference | W | p (Holm) | r | Result |
|---|---|---|---|---|---|---|---|---|---|---|---|
| H2a | B0+RS vs B0 | IoU | superiority | 891 | 76 | 0.006 [0.002, 0.010] | -0.000 | 181572 | .801 | 0.01 | n.s. |
| H2a | B0+RS vs B0 | APLS | superiority | 881 | 86 | -0.034 [-0.043, -0.026] | -0.025 | 87746 | < .001 | -0.49 | favors B0 |
| H2b | B0+M2 vs B0 | APLS | superiority | 881 | 86 | -0.018 [-0.025, -0.011] | -0.009 | 128579 | < .001 | -0.28 | favors B0 |
| H2c (M3) | B0+M3 vs B0 | IoU | superiority | 890 | 77 | -0.044 [-0.054, -0.034] | -0.030 | 68814 | < .001 | -0.62 | favors B0 |
| H2c (M3) | B0+M3 vs B0 | Relaxed F1 | superiority | 887 | 80 | -0.016 [-0.026, -0.004] | -0.009 | 143008 | < .001 | -0.21 | favors B0 |
| H2c (M4) | B0+M4 vs B0 | IoU | superiority | 889 | 78 | -0.051 [-0.059, -0.043] | -0.029 | 46030 | < .001 | -0.75 | favors B0 |
| H2c (M4) | B0+M4 vs B0 | Relaxed F1 | superiority | 889 | 78 | -0.076 [-0.091, -0.062] | -0.041 | 74511 | < .001 | -0.59 | favors B0 |
| H2d | B0+M5 vs B0 | Completeness | superiority | 881 | 86 | 0.036 [0.031, 0.041] | 0.025 | 52964 | < .001 | 0.71 | favors B0+M5 |
| H2d | B0+M5 vs B0 | Correctness | noninferiority (0.02) | 862 | 105 | 0.044 [0.035, 0.053] | 0.026 | 76361 |  | 0.57 | non-inferior |
| H2e | B0+M6 vs B0 | IoU | superiority | 884 | 83 | 0.005 [0.002, 0.008] | 0.006 | 126411 | < .001 | 0.30 | favors B0+M6 |
| H2e | B0+M6 vs B0 | Relaxed F1 | superiority | 884 | 83 | 0.012 [0.006, 0.019] | 0.009 | 130931 | < .001 | 0.27 | favors B0+M6 |
| H2e | B0+M6 vs B0 | clDice | superiority | 884 | 83 | 0.019 [0.013, 0.025] | 0.015 | 107084 | < .001 | 0.40 | favors B0+M6 |
| H2e | B0+M6 vs B0 | APLS | superiority | 881 | 86 | -0.004 [-0.009, 0.000] | 0.000 | 154679 | .116 | -0.08 | n.s. |
<!-- /table -->

<!-- table: e_a3: hypotheses -->
| Hypothesis | Comparisons | Comparisons holding | Status | Contradicted |
|---|---|---|---|---|
| H2a | 1 | 0 | not supported | B0+RS vs B0: apls |
| H2b | 1 | 0 | not supported | B0+M2 vs B0: apls |
| H2c (M3) | 1 | 0 | not supported | B0+M3 vs B0: iou; B0+M3 vs B0: relaxed_f1 |
| H2c (M4) | 1 | 0 | not supported | B0+M4 vs B0: iou; B0+M4 vs B0: relaxed_f1 |
| H2d | 1 | 1 | supported |  |
| H2e | 1 | 0 | not supported |  |
<!-- /table -->

#### Exploratory tests

<!-- table: e_a3: exploratory tests -->
| Hypothesis | Comparison | Metric | Check | Pairs | Dropped | Mean difference [95% CI] | Median difference | W | p | r | Result |
|---|---|---|---|---|---|---|---|---|---|---|---|
|  | B0+M1 vs B0 | IoU | superiority | 889 | 78 | -0.010 [-0.013, -0.007] | -0.009 | 116778 | < .001 | -0.36 | favors B0 |
|  | B0+M1 vs B0 | APLS | superiority | 881 | 86 | -0.035 [-0.042, -0.030] | -0.020 | 73823 | < .001 | -0.58 | favors B0 |
|  | B0 (m7) vs B0 | APLS | superiority | 881 | 86 | 0.017 [0.015, 0.019] | 0.012 | 36802 | < .001 | 0.78 | favors B0 (m7) |
|  | B0+M5 (m7) vs B0+M5 | APLS | superiority | 881 | 86 | 0.012 [0.011, 0.014] | 0.008 | 56203 | < .001 | 0.67 | favors B0+M5 (m7) |
<!-- /table -->

#### Pooled metrics

<!-- table: e_a3: pooled metrics -->
| Arm | Target | Runs | IoU | Completeness | Correctness | Relaxed F1 | Quality | clDice | Mean APLS | Width (px) |
|---|---|---|---|---|---|---|---|---|---|---|
| B0 | val | 3 | 0.282 ± 0.005 | 0.440 ± 0.012 | 0.652 ± 0.008 | 0.525 ± 0.009 | 0.354 ± 0.008 | 0.527 ± 0.010 | 0.317 ± 0.011 | 10.296 ± 0.586 |
| B0 | test | 3 | 0.279 ± 0.003 | 0.442 ± 0.006 | 0.670 ± 0.009 | 0.532 ± 0.003 | 0.361 ± 0.003 | 0.527 ± 0.005 | 0.302 ± 0.006 | 9.869 ± 0.584 |
| B0+M1 | val | 3 | 0.277 ± 0.005 | 0.418 ± 0.017 | 0.665 ± 0.019 | 0.513 ± 0.011 | 0.343 ± 0.011 | 0.510 ± 0.013 | 0.280 ± 0.027 | 9.876 ± 0.469 |
| B0+M1 | test | 3 | 0.273 ± 0.005 | 0.416 ± 0.015 | 0.682 ± 0.021 | 0.517 ± 0.007 | 0.347 ± 0.007 | 0.509 ± 0.013 | 0.266 ± 0.030 | 9.568 ± 0.437 |
| B0+RS | val | 3 | 0.280 ± 0.000 | 0.422 ± 0.007 | 0.677 ± 0.006 | 0.520 ± 0.004 | 0.348 ± 0.004 | 0.528 ± 0.006 | 0.273 ± 0.003 | 10.738 ± 0.462 |
| B0+RS | test | 3 | 0.280 ± 0.001 | 0.433 ± 0.009 | 0.694 ± 0.005 | 0.533 ± 0.006 | 0.361 ± 0.005 | 0.533 ± 0.006 | 0.267 ± 0.003 | 10.315 ± 0.537 |
| B0+M2 | val | 3 | 0.273 ± 0.003 | 0.429 ± 0.006 | 0.633 ± 0.009 | 0.512 ± 0.005 | 0.353 ± 0.007 | 0.504 ± 0.003 | 0.295 ± 0.016 | 9.240 ± 0.490 |
| B0+M2 | test | 3 | 0.271 ± 0.002 | 0.433 ± 0.006 | 0.646 ± 0.010 | 0.519 ± 0.007 | 0.357 ± 0.005 | 0.508 ± 0.004 | 0.283 ± 0.016 | 9.233 ± 0.359 |
| B0+M3 | val | 3 | 0.235 ± 0.001 | 0.393 ± 0.009 | 0.654 ± 0.025 | 0.491 ± 0.011 | 0.323 ± 0.009 | 0.558 ± 0.008 | 0.269 ± 0.006 | 18.404 ± 0.239 |
| B0+M3 | test | 3 | 0.231 ± 0.000 | 0.399 ± 0.006 | 0.676 ± 0.020 | 0.502 ± 0.010 | 0.332 ± 0.009 | 0.555 ± 0.007 | 0.263 ± 0.005 | 17.565 ± 0.149 |
| B0+M4 | val | 3 | 0.239 ± 0.002 | 0.335 ± 0.013 | 0.675 ± 0.028 | 0.447 ± 0.006 | 0.284 ± 0.006 | 0.466 ± 0.011 | 0.220 ± 0.022 | 11.493 ± 0.902 |
| B0+M4 | test | 3 | 0.225 ± 0.003 | 0.314 ± 0.014 | 0.692 ± 0.031 | 0.432 ± 0.007 | 0.271 ± 0.007 | 0.444 ± 0.009 | 0.201 ± 0.023 | 11.010 ± 0.879 |
| B0+M5 | val | 3 | 0.286 ± 0.006 | 0.472 ± 0.004 | 0.677 ± 0.007 | 0.556 ± 0.005 | 0.383 ± 0.005 | 0.581 ± 0.002 | 0.351 ± 0.004 | 12.760 ± 0.752 |
| B0+M5 | test | 3 | 0.284 ± 0.005 | 0.473 ± 0.005 | 0.696 ± 0.009 | 0.563 ± 0.006 | 0.390 ± 0.006 | 0.579 ± 0.006 | 0.334 ± 0.005 | 12.065 ± 0.695 |
| B0+M6 | val | 3 | 0.294 ± 0.001 | 0.439 ± 0.003 | 0.727 ± 0.005 | 0.548 ± 0.001 | 0.374 ± 0.001 | 0.562 ± 0.002 | 0.316 ± 0.004 | 11.001 ± 0.219 |
| B0+M6 | test | 3 | 0.291 ± 0.001 | 0.441 ± 0.003 | 0.741 ± 0.005 | 0.553 ± 0.001 | 0.380 ± 0.001 | 0.559 ± 0.001 | 0.297 ± 0.005 | 10.407 ± 0.172 |
<!-- /table -->

#### Results per AOI

<!-- table: e_a3: per AOI -->
| Arm | AOI | Chips | IoU | Relaxed F1 | APLS |
|---|---|---|---|---|---|
| B0 | Khartoum | 50 | 0.332 | 0.620 | 0.406 |
| B0 | Moscow | 272 | 0.153 | 0.279 | 0.189 |
| B0 | Mumbai | 197 | 0.159 | 0.272 | 0.142 |
| B0 | Paris | 48 | 0.206 | 0.384 | 0.268 |
| B0 | Shanghai | 213 | 0.169 | 0.327 | 0.134 |
| B0 | Vegas | 187 | 0.460 | 0.821 | 0.736 |
| B0+M1 | Khartoum | 50 | 0.326 | 0.600 | 0.375 |
| B0+M1 | Moscow | 272 | 0.148 | 0.275 | 0.147 |
| B0+M1 | Mumbai | 197 | 0.154 | 0.277 | 0.121 |
| B0+M1 | Paris | 48 | 0.214 | 0.398 | 0.257 |
| B0+M1 | Shanghai | 213 | 0.150 | 0.289 | 0.106 |
| B0+M1 | Vegas | 187 | 0.444 | 0.800 | 0.684 |
| B0+RS | Khartoum | 50 | 0.319 | 0.584 | 0.326 |
| B0+RS | Moscow | 272 | 0.155 | 0.289 | 0.149 |
| B0+RS | Mumbai | 197 | 0.175 | 0.289 | 0.109 |
| B0+RS | Paris | 48 | 0.245 | 0.477 | 0.286 |
| B0+RS | Shanghai | 213 | 0.189 | 0.367 | 0.130 |
| B0+RS | Vegas | 187 | 0.451 | 0.812 | 0.673 |
| B0+M2 | Khartoum | 50 | 0.326 | 0.613 | 0.353 |
| B0+M2 | Moscow | 272 | 0.161 | 0.293 | 0.179 |
| B0+M2 | Mumbai | 197 | 0.179 | 0.319 | 0.145 |
| B0+M2 | Paris | 48 | 0.215 | 0.412 | 0.261 |
| B0+M2 | Shanghai | 213 | 0.175 | 0.332 | 0.129 |
| B0+M2 | Vegas | 187 | 0.457 | 0.818 | 0.684 |
| B0+M3 | Khartoum | 50 | 0.259 | 0.572 | 0.389 |
| B0+M3 | Moscow | 272 | 0.136 | 0.269 | 0.140 |
| B0+M3 | Mumbai | 197 | 0.161 | 0.277 | 0.158 |
| B0+M3 | Paris | 48 | 0.188 | 0.412 | 0.265 |
| B0+M3 | Shanghai | 213 | 0.169 | 0.336 | 0.144 |
| B0+M3 | Vegas | 187 | 0.309 | 0.771 | 0.604 |
| B0+M4 | Khartoum | 50 | 0.257 | 0.497 | 0.206 |
| B0+M4 | Moscow | 272 | 0.143 | 0.273 | 0.143 |
| B0+M4 | Mumbai | 197 | 0.160 | 0.276 | 0.123 |
| B0+M4 | Paris | 48 | 0.186 | 0.364 | 0.182 |
| B0+M4 | Shanghai | 213 | 0.110 | 0.214 | 0.067 |
| B0+M4 | Vegas | 187 | 0.333 | 0.645 | 0.488 |
| B0+M5 | Khartoum | 50 | 0.327 | 0.639 | 0.441 |
| B0+M5 | Moscow | 272 | 0.177 | 0.334 | 0.233 |
| B0+M5 | Mumbai | 197 | 0.193 | 0.324 | 0.186 |
| B0+M5 | Paris | 48 | 0.209 | 0.421 | 0.279 |
| B0+M5 | Shanghai | 213 | 0.191 | 0.388 | 0.171 |
| B0+M5 | Vegas | 187 | 0.443 | 0.830 | 0.741 |
| B0+M6 | Khartoum | 50 | 0.349 | 0.649 | 0.424 |
| B0+M6 | Moscow | 272 | 0.172 | 0.320 | 0.196 |
| B0+M6 | Mumbai | 197 | 0.189 | 0.309 | 0.147 |
| B0+M6 | Paris | 48 | 0.209 | 0.407 | 0.254 |
| B0+M6 | Shanghai | 213 | 0.155 | 0.309 | 0.108 |
| B0+M6 | Vegas | 187 | 0.466 | 0.833 | 0.731 |
<!-- /table -->

### E-A4: label quantity and tile filter

E-A4 trains one seed of B0 on block subsets of the training set and with other tile filter thresholds. Its results are descriptive.

#### Test chip metrics

<!-- table: e_a4: chip metrics -->
| Arm | Runs | IoU | Relaxed F1 | clDice | APLS |
|---|---|---|---|---|---|
| B0 | 1 | 0.239 [0.220, 0.260] | 0.433 [0.399, 0.469] | 0.415 [0.384, 0.449] | 0.301 [0.266, 0.341] |
| 10% of blocks | 1 | 0.213 [0.196, 0.232] | 0.406 [0.375, 0.440] | 0.379 [0.350, 0.411] | 0.216 [0.187, 0.252] |
| 30% of blocks | 1 | 0.217 [0.198, 0.237] | 0.399 [0.366, 0.436] | 0.380 [0.349, 0.413] | 0.248 [0.216, 0.287] |
| 0 ways | 1 | 0.241 [0.222, 0.261] | 0.442 [0.408, 0.479] | 0.427 [0.394, 0.461] | 0.292 [0.258, 0.332] |
| 10 ways | 1 | 0.241 [0.223, 0.261] | 0.442 [0.410, 0.478] | 0.426 [0.396, 0.459] | 0.285 [0.253, 0.325] |
| 50 ways | 1 | 0.223 [0.203, 0.246] | 0.402 [0.366, 0.440] | 0.381 [0.349, 0.417] | 0.280 [0.244, 0.322] |
<!-- /table -->

#### Differences from B0 on the test chips

<!-- table: e_a4: differences -->
| Comparison | Metric | Pairs | Mean difference [95% CI] |
|---|---|---|---|
| 10% of blocks vs B0 | IoU | 889 | -0.025 [-0.031, -0.020] |
| 10% of blocks vs B0 | Relaxed F1 | 888 | -0.025 [-0.036, -0.016] |
| 10% of blocks vs B0 | APLS | 881 | -0.085 [-0.098, -0.074] |
| 30% of blocks vs B0 | IoU | 885 | -0.025 [-0.030, -0.021] |
| 30% of blocks vs B0 | Relaxed F1 | 884 | -0.038 [-0.047, -0.030] |
| 30% of blocks vs B0 | APLS | 881 | -0.053 [-0.062, -0.045] |
| 0 ways vs B0 | IoU | 883 | -0.002 [-0.006, 0.001] |
| 0 ways vs B0 | Relaxed F1 | 883 | 0.004 [-0.004, 0.012] |
| 0 ways vs B0 | APLS | 881 | -0.009 [-0.014, -0.002] |
| 10 ways vs B0 | IoU | 887 | -0.001 [-0.005, 0.004] |
| 10 ways vs B0 | Relaxed F1 | 887 | 0.006 [-0.002, 0.015] |
| 10 ways vs B0 | APLS | 881 | -0.016 [-0.023, -0.008] |
| 50 ways vs B0 | IoU | 883 | -0.020 [-0.025, -0.014] |
| 50 ways vs B0 | Relaxed F1 | 883 | -0.037 [-0.048, -0.026] |
| 50 ways vs B0 | APLS | 881 | -0.021 [-0.030, -0.013] |
<!-- /table -->

#### Pooled metrics

<!-- table: e_a4: pooled metrics -->
| Arm | Target | Runs | IoU | Completeness | Correctness | Relaxed F1 | Quality | clDice | Mean APLS | Width (px) |
|---|---|---|---|---|---|---|---|---|---|---|
| B0 | val | 1 | 0.285 | 0.439 | 0.661 | 0.527 | 0.356 | 0.521 | 0.314 | 9.620 |
| B0 | test | 1 | 0.282 | 0.441 | 0.678 | 0.534 | 0.363 | 0.523 | 0.301 | 9.210 |
| 10% of blocks | val | 1 | 0.255 | 0.425 | 0.603 | 0.499 | 0.329 | 0.472 | 0.232 | 9.118 |
| 10% of blocks | test | 1 | 0.249 | 0.412 | 0.603 | 0.490 | 0.320 | 0.465 | 0.216 | 9.026 |
| 30% of blocks | val | 1 | 0.263 | 0.409 | 0.617 | 0.492 | 0.323 | 0.487 | 0.264 | 9.955 |
| 30% of blocks | test | 1 | 0.258 | 0.403 | 0.642 | 0.495 | 0.326 | 0.483 | 0.248 | 9.536 |
| 0 ways | val | 1 | 0.285 | 0.440 | 0.680 | 0.534 | 0.361 | 0.536 | 0.300 | 10.419 |
| 0 ways | test | 1 | 0.283 | 0.442 | 0.697 | 0.541 | 0.368 | 0.536 | 0.292 | 10.024 |
| 10 ways | val | 1 | 0.280 | 0.437 | 0.661 | 0.526 | 0.354 | 0.526 | 0.298 | 10.605 |
| 10 ways | test | 1 | 0.278 | 0.440 | 0.673 | 0.532 | 0.360 | 0.526 | 0.285 | 10.177 |
| 50 ways | val | 1 | 0.273 | 0.408 | 0.657 | 0.503 | 0.333 | 0.499 | 0.294 | 9.485 |
| 50 ways | test | 1 | 0.269 | 0.406 | 0.679 | 0.508 | 0.338 | 0.496 | 0.280 | 9.019 |
<!-- /table -->

### E-A5: fine-tuning with human labels

E-A5 fine-tunes each seed of the final model, B0+M5, on the human labels of 1%, 5%, and 10% of the training chips with human labels. Each run starts from the best checkpoint of B0+M5 with the same seed and trains 2,000 steps at 0.1 times the learning rate of B0+M5. Six Wilcoxon tests compare each fraction with B0+M5 on chip IoU and chip APLS, with Holm correction over the six.

#### Test chip metrics

<!-- table: e_a5: chip metrics -->
| Arm | Runs | IoU | Relaxed F1 | clDice | APLS |
|---|---|---|---|---|---|
| B0+M5 | 3 | 0.249 [0.232, 0.267] | 0.472 [0.439, 0.506] | 0.472 [0.442, 0.503] | 0.334 [0.300, 0.372] |
| 1% human labels | 3 | 0.320 [0.303, 0.339] | 0.589 [0.561, 0.618] | 0.534 [0.508, 0.561] | 0.387 [0.359, 0.418] |
| 5% human labels | 3 | 0.332 [0.313, 0.351] | 0.602 [0.573, 0.631] | 0.549 [0.522, 0.576] | 0.390 [0.360, 0.423] |
| 10% human labels | 3 | 0.339 [0.321, 0.358] | 0.613 [0.585, 0.642] | 0.560 [0.533, 0.587] | 0.393 [0.364, 0.427] |
<!-- /table -->

#### Tests against B0+M5

<!-- table: e_a5: tests -->
| Hypothesis | Comparison | Metric | Check | Pairs | Dropped | Mean difference [95% CI] | Median difference | W | p (Holm) | r | Result |
|---|---|---|---|---|---|---|---|---|---|---|---|
|  | 1% human labels vs B0+M5 | IoU | superiority | 886 | 81 | 0.073 [0.065, 0.081] | 0.072 | 28016 | < .001 | 0.85 | favors 1% human labels |
|  | 1% human labels vs B0+M5 | APLS | superiority | 881 | 86 | 0.053 [0.040, 0.067] | 0.036 | 97329 | < .001 | 0.45 | favors 1% human labels |
|  | 5% human labels vs B0+M5 | IoU | superiority | 890 | 77 | 0.085 [0.075, 0.094] | 0.078 | 21705 | < .001 | 0.88 | favors 5% human labels |
|  | 5% human labels vs B0+M5 | APLS | superiority | 881 | 86 | 0.056 [0.042, 0.071] | 0.028 | 97587 | < .001 | 0.45 | favors 5% human labels |
|  | 10% human labels vs B0+M5 | IoU | superiority | 889 | 78 | 0.092 [0.082, 0.102] | 0.080 | 13764 | < .001 | 0.93 | favors 10% human labels |
|  | 10% human labels vs B0+M5 | APLS | superiority | 881 | 86 | 0.060 [0.047, 0.075] | 0.031 | 90511 | < .001 | 0.49 | favors 10% human labels |
<!-- /table -->

#### Pooled metrics

<!-- table: e_a5: pooled metrics -->
| Arm | Target | Runs | IoU | Completeness | Correctness | Relaxed F1 | Quality | clDice | Mean APLS | Width (px) |
|---|---|---|---|---|---|---|---|---|---|---|
| B0+M5 | val | 3 | 0.286 ± 0.006 | 0.472 ± 0.004 | 0.677 ± 0.007 | 0.556 ± 0.005 | 0.383 ± 0.005 | 0.581 ± 0.002 | 0.351 ± 0.004 | 12.760 ± 0.752 |
| B0+M5 | test | 3 | 0.284 ± 0.005 | 0.473 ± 0.005 | 0.696 ± 0.009 | 0.563 ± 0.006 | 0.390 ± 0.006 | 0.579 ± 0.006 | 0.334 ± 0.005 | 12.065 ± 0.695 |
| 1% human labels | val | 3 | 0.352 ± 0.003 | 0.615 ± 0.011 | 0.712 ± 0.019 | 0.660 ± 0.003 | 0.490 ± 0.003 | 0.607 ± 0.005 | 0.395 ± 0.014 | 7.276 ± 0.183 |
| 1% human labels | test | 3 | 0.349 ± 0.002 | 0.615 ± 0.013 | 0.713 ± 0.016 | 0.661 ± 0.003 | 0.491 ± 0.003 | 0.604 ± 0.004 | 0.387 ± 0.012 | 7.073 ± 0.163 |
| 5% human labels | val | 3 | 0.369 ± 0.003 | 0.616 ± 0.008 | 0.758 ± 0.004 | 0.680 ± 0.005 | 0.512 ± 0.006 | 0.628 ± 0.006 | 0.396 ± 0.015 | 7.113 ± 0.045 |
| 5% human labels | test | 3 | 0.365 ± 0.004 | 0.616 ± 0.009 | 0.755 ± 0.001 | 0.678 ± 0.006 | 0.510 ± 0.007 | 0.623 ± 0.006 | 0.390 ± 0.010 | 6.914 ± 0.061 |
| 10% human labels | val | 3 | 0.373 ± 0.003 | 0.621 ± 0.007 | 0.763 ± 0.008 | 0.685 ± 0.005 | 0.517 ± 0.006 | 0.634 ± 0.004 | 0.404 ± 0.009 | 7.183 ± 0.105 |
| 10% human labels | test | 3 | 0.370 ± 0.004 | 0.623 ± 0.009 | 0.759 ± 0.010 | 0.685 ± 0.005 | 0.517 ± 0.006 | 0.630 ± 0.004 | 0.393 ± 0.006 | 6.955 ± 0.098 |
<!-- /table -->

#### Results per AOI

<!-- table: e_a5: per AOI -->
| Arm | AOI | Chips | IoU | Relaxed F1 | APLS |
|---|---|---|---|---|---|
| B0+M5 | Khartoum | 50 | 0.327 | 0.639 | 0.441 |
| B0+M5 | Moscow | 272 | 0.177 | 0.334 | 0.233 |
| B0+M5 | Mumbai | 197 | 0.193 | 0.324 | 0.186 |
| B0+M5 | Paris | 48 | 0.209 | 0.421 | 0.279 |
| B0+M5 | Shanghai | 213 | 0.191 | 0.388 | 0.171 |
| B0+M5 | Vegas | 187 | 0.443 | 0.830 | 0.741 |
| 1% human labels | Khartoum | 50 | 0.361 | 0.661 | 0.430 |
| 1% human labels | Moscow | 272 | 0.270 | 0.518 | 0.312 |
| 1% human labels | Mumbai | 197 | 0.211 | 0.406 | 0.211 |
| 1% human labels | Paris | 48 | 0.251 | 0.473 | 0.261 |
| 1% human labels | Shanghai | 213 | 0.309 | 0.588 | 0.328 |
| 1% human labels | Vegas | 187 | 0.488 | 0.830 | 0.697 |
| 5% human labels | Khartoum | 50 | 0.374 | 0.679 | 0.423 |
| 5% human labels | Moscow | 272 | 0.283 | 0.533 | 0.311 |
| 5% human labels | Mumbai | 197 | 0.195 | 0.382 | 0.179 |
| 5% human labels | Paris | 48 | 0.285 | 0.524 | 0.300 |
| 5% human labels | Shanghai | 213 | 0.334 | 0.619 | 0.335 |
| 5% human labels | Vegas | 187 | 0.496 | 0.838 | 0.716 |
| 10% human labels | Khartoum | 50 | 0.376 | 0.683 | 0.379 |
| 10% human labels | Moscow | 272 | 0.296 | 0.553 | 0.326 |
| 10% human labels | Mumbai | 197 | 0.218 | 0.421 | 0.207 |
| 10% human labels | Paris | 48 | 0.265 | 0.491 | 0.269 |
| 10% human labels | Shanghai | 213 | 0.335 | 0.618 | 0.330 |
| 10% human labels | Vegas | 187 | 0.500 | 0.841 | 0.721 |
<!-- /table -->

### Compute

<!-- table: phase3: compute -->
| Experiment | Stages | GPU-hours | CPU hours |
|---|---|---|---|
| Benchmark and E-A2 pilots | 1 | 0.58 | 0.00 |
| E-A2 | 5 | 9.63 | 0.00 |
| E-A3 stage 1 | 2 | 1.72 | 0.00 |
| E-A4 | 2 | 1.86 | 0.00 |
| E-A3 stage 2 | 2 | 9.28 | 0.00 |
| E-A3 M7 | 1 | 0.00 | 0.87 |
| E-A5 | 2 | 1.70 | 0.00 |
| Total | 15 | 24.77 | 0.87 |
<!-- /table -->

## Phase 4: graphs and missing roads

Phase 4 converts the predictions of B0 and the final model B0+M5 into road graphs. It then tests the use case that Meta deployed, the recovery of roads that OSM lacks (E-A6). F equals B0 after Phase 3. Phase 4 ran on the saved test predictions on the CPU and used no GPU-hours. The design of E-A6 was preregistered in commit 82d10fd before its first run.

### Road graphs and APLS

`orx vectorize` turns the predictions of a run into one road graph per chip and writes the graphs to a GeoPackage. The GeoPackage holds an edge layer and a node layer per AOI in the projected coordinate reference system of the AOI. With M7, each of the six test runs of B0 and B0+M5 yields 18,369 to 21,560 edges and 1,096 to 1,165 km of road. The edge lengths per chip equal those of the M7 evaluation in Phase 3, so the GeoPackage files hold the graphs behind the M7 APLS. On the test chips, B0 reaches a mean APLS of 0.302 ± 0.006 over three seeds and 0.319 ± 0.005 with M7. B0+M5 reaches 0.334 ± 0.005 and 0.346 ± 0.003 with M7.

### E-A6: missing-road recovery

E-A6 deletes 20% of the current OSM ways of each AOI and road class in the test region with three seeds. Each deletion removes 3,163 of the 15,822 ways in the test region. The M7 graph of each run is then conflated against the remaining OSM. The candidates are the graph parts farther than 5 m from every remaining way, in connected pieces of at least 10 m. A line part within 5 m of another geometry matches it. Precision is the share of candidate length that matches a human centerline. The deleted roads are the human centerline parts within 5 m of a deleted way and farther than 5 m from every remaining way. The absent roads are the human centerline parts farther than 5 m from every way of the snapshot. Each ratio pools nine runs, which are three training seeds times three deletion seeds.

Both models recover most deleted roads and few absent roads. B0 recovers 0.718 [0.676, 0.757] of the deleted road length, and B0+M5 recovers 0.742 [0.704, 0.777]. For absent roads, the recall falls to 0.185 [0.165, 0.206] and 0.210 [0.190, 0.232]. Absent roads make up 585.4 km, or 33.9% of the 1,728.7 km of human centerlines. Deleted roads make up 201.2 km. Precision is 0.772 [0.744, 0.793] for B0 and 0.778 [0.749, 0.799] for B0+M5. Hence 22% to 23% of the candidate length lies farther than 5 m from every human centerline.

B0+M5 recovers more roads than B0 at a similar precision. Its recall of deleted roads is higher by 0.023 [0.017, 0.032], and its recall of absent roads is higher by 0.025 [0.021, 0.031]. Its precision differs by 0.006 [-0.001, 0.013]. B0+M5 proposes 0.16 [0.12, 0.21] km more candidate road per km², and its number of pieces changes by -1.3 [-2.1, -0.5] per km². These comparisons are exploratory. The review load is 49.8 candidate pieces and 2.86 km of candidate road per km² of imagery for B0, and 48.5 pieces and 3.02 km for B0+M5.

The recall of deleted roads depends on the city and the road class. It is highest in Vegas (0.944 for B0 and 0.942 for B0+M5) and lowest in Mumbai (0.434 and 0.468). Precision ranges from 0.700 in Paris to 0.884 in Shanghai. Motorways reach the highest recall (0.860 and 0.880). Primary, secondary, tertiary, and residential roads reach 0.758 to 0.843. Service roads form the largest class with 1,515 deleted ways per seed and reach 0.601 and 0.624. Link roads and living streets reach at most 0.713.

The deletion therefore measures the recovery of roads that OSM maps. Roads that OSM lacks are recovered at about a quarter of that rate. The Phase 1 noise analysis found that 20.4% of the human length on the training chips lies farther than 10 m from current OSM, and 50.8% in Shanghai. The low recall of absent roads is consistent with a model that learns which roads OSM maps. A deletion experiment on OSM thus overstates the recall on roads that are missing from OSM. Absent roads also include OSM roads that lie more than 5 m from their human centerline, which a model aligned with the imagery can recover.

Nobody reviewed the candidates. The share of the unmatched candidate length that shows real roads without a human label is therefore unknown. The candidate files and the GeoPackage files stay out of the repository. The candidates combine predictions on SpaceNet imagery under the Creative Commons Attribution-ShareAlike 4.0 license with a conflation against OSM under the ODbL, and the two licenses differ. `orx ablate --matrix e_a6 --stage missing` recreates both from the saved predictions in about 2 min on the CPU. `results/e_a6/deleted_ways.csv` lists the deleted OSM ways of every seed.

#### Missing roads in the test region

<!-- table: e_a6: missing roads -->
| AOI | Test chips | Valid km² | Centerline km | Ways in the test region | Deleted ways | Deleted road km | Absent road km |
|---|---|---|---|---|---|---|---|
| Khartoum | 50 | 5.7 | 133.8 | 787 | 157 | 16.8 | 38.0 |
| Moscow | 272 | 30.3 | 423.4 | 5,136 | 1,028 | 45.5 | 172.4 |
| Mumbai | 197 | 29.7 | 251.3 | 3,407 | 680 | 27.1 | 77.0 |
| Paris | 48 | 4.5 | 44.4 | 728 | 145 | 5.1 | 12.7 |
| Shanghai | 213 | 27.1 | 444.0 | 1,256 | 252 | 34.0 | 264.8 |
| Vegas | 187 | 22.7 | 431.9 | 4,508 | 901 | 72.8 | 20.5 |
| Total | 967 | 120.1 | 1,728.7 | 15,822 | 3,163 | 201.2 | 585.4 |
<!-- /table -->

#### Recovery

<!-- table: e_a6: recovery -->
| Outcome | Model | Pooled | 95% CI | Runs, mean ± SD |
|---|---|---|---|---|
| Precision | B0 | 0.772 | [0.744, 0.793] | 0.773 ± 0.016 |
| Precision | B0+M5 | 0.778 | [0.749, 0.799] | 0.778 ± 0.010 |
| Precision | B0+M5 minus B0 | +0.006 | [-0.001, 0.013] | +0.005 ± 0.008 |
| Recall of deleted roads | B0 | 0.718 | [0.676, 0.757] | 0.719 ± 0.010 |
| Recall of deleted roads | B0+M5 | 0.742 | [0.704, 0.777] | 0.742 ± 0.009 |
| Recall of deleted roads | B0+M5 minus B0 | +0.023 | [0.017, 0.032] | +0.023 ± 0.010 |
| Recall of absent roads | B0 | 0.185 | [0.165, 0.206] | 0.185 ± 0.009 |
| Recall of absent roads | B0+M5 | 0.210 | [0.190, 0.232] | 0.210 ± 0.006 |
| Recall of absent roads | B0+M5 minus B0 | +0.025 | [0.021, 0.031] | +0.025 ± 0.014 |
| Candidate pieces per km² | B0 | 49.8 | [44.9, 54.7] | 49.8 ± 2.4 |
| Candidate pieces per km² | B0+M5 | 48.5 | [44.0, 53.1] | 48.5 ± 0.8 |
| Candidate pieces per km² | B0+M5 minus B0 | -1.3 | [-2.1, -0.5] | -1.3 ± 1.8 |
| Candidate km per km² | B0 | 2.86 | [2.59, 3.14] | 2.86 ± 0.14 |
| Candidate km per km² | B0+M5 | 3.02 | [2.74, 3.31] | 3.02 ± 0.04 |
| Candidate km per km² | B0+M5 minus B0 | +0.16 | [0.12, 0.21] | +0.16 ± 0.14 |
<!-- /table -->

#### Recall of deleted roads per road class

<!-- table: e_a6: road classes -->
| Road class | Ways in the test region | Deleted ways | Deleted road km | Recall B0 | Recall B0+M5 |
|---|---|---|---|---|---|
| service | 7,576 | 1,515 | 62.1 | 0.601 | 0.624 |
| residential | 4,353 | 870 | 76.1 | 0.778 | 0.812 |
| tertiary | 1,109 | 222 | 18.8 | 0.819 | 0.843 |
| primary | 901 | 181 | 15.6 | 0.787 | 0.758 |
| secondary | 899 | 181 | 15.2 | 0.792 | 0.812 |
| unclassified | 339 | 67 | 7.5 | 0.598 | 0.666 |
| motorway_link | 118 | 24 | 1.7 | 0.713 | 0.650 |
| primary_link | 117 | 24 | 0.8 | 0.612 | 0.587 |
| motorway | 113 | 22 | 2.6 | 0.860 | 0.880 |
| secondary_link | 112 | 22 | 0.6 | 0.250 | 0.243 |
| living_street | 76 | 16 | 0.6 | 0.337 | 0.413 |
| tertiary_link | 47 | 8 | 0.1 | 0.495 | 0.542 |
| trunk | 47 | 9 | 1.5 | 0.673 | 0.660 |
| trunk_link | 15 | 2 | 0.0 | 0.000 | 0.000 |
<!-- /table -->

#### Results per AOI

<!-- table: e_a6: per AOI -->
| AOI | Precision B0 | Precision B0+M5 | Recall of deleted B0 | Recall of deleted B0+M5 |
|---|---|---|---|---|
| Khartoum | 0.784 | 0.786 | 0.848 | 0.871 |
| Moscow | 0.737 | 0.755 | 0.566 | 0.598 |
| Mumbai | 0.733 | 0.726 | 0.434 | 0.468 |
| Paris | 0.700 | 0.735 | 0.810 | 0.812 |
| Shanghai | 0.862 | 0.884 | 0.590 | 0.650 |
| Vegas | 0.776 | 0.761 | 0.944 | 0.942 |
<!-- /table -->

## Phase 5: Track B layered road features

The designs, hypotheses, and analysis plans of E-B1 to E-B4 are in `docs/preregistration.md`, committed in 0d7753f before the first Phase 5 training run. Every arm trains a U-Net with the ImageNet ResNet-34 encoder on the Dutch blocks. The arms of E-B1, E-B2, and E-B4 run three seeds, and the variants of E-B3 run seed 0. The test set T2 holds the automatic labels of the 800 Zoetermeer blocks. The gold set T1 is ready for annotation by the user, and its protocol is fixed in `docs/preregistration.md`. Tile metrics are averaged over the seeds of an arm. Each CI is a BCa bootstrap over groups of 3 x 3 blocks with 10,000 resamples.

### Summary

H3a and H3b are supported, and H3c is not supported. The surface layer carries the H3a effect, and fewer spurious markings carry the H3b effect. A post-hoc control attributes 66% of the H3a effect in R and 73% in SR to the use of partial labels. Fewer spurious markings of the layered head carry the rest. On the tile mIoU over the layers with labeled positives, SR layered falls 0.006 below R layered in a post-hoc test.

The layered head raises tile mIoU over the flat head by 0.271 [0.251, 0.290] with real training (R) and by 0.281 [0.264, 0.298] with synthetic pretraining and real fine-tuning (SR). Both lower bounds lie far above the non-inferiority bound of -0.02. Surface IoU rises by 0.275 [0.253, 0.297] in R and by 0.247 [0.227, 0.268] in SR. The marking layers show no consistent difference. In R, line IoU changes by 0.001 [-0.001, 0.005], and arrow IoU changes by -0.005 [-0.011, -0.001].

The flat head receives few surface labels. A flat pixel carries no label when its class depends on an unknown layer, and the marking layers are unknown on municipal paved ground. In the training blocks, the five flat classes other than background hold 86.9 M pixels, and the surface layer holds 483.8 M positive pixels (`results/data_nl/frequencies.csv`). The flat head thus learns the carriageway from about 18% of the pixels that the layered head learns from, mostly on Rijkswaterstaat roads. Its pooled test surface IoU is 0.279 ± 0.017, against 0.497 ± 0.020 for the layered head. The H3a test therefore combines two causes: the output structure of the heads and their use of partial labels.

The post-hoc control separates the two causes. It trains the flat head with a partial-label loss, so the flat head learns from the same labels as the layered head. This loss raises the tile mIoU of the flat head by 0.179 [0.164, 0.194] in R and by 0.204 [0.187, 0.221] in SR, which is 66% and 73% of the H3a effect. The surface IoU of the flat partial head matches that of the layered head, with differences of 0.003 [-0.003, 0.009] in R and 0.003 [-0.005, 0.009] in SR. The layered head still exceeds the flat partial head in tile mIoU by 0.091 [0.082, 0.100] in R and by 0.077 [0.067, 0.086] in SR (both p < .001). Spurious marking layers carry this gap. The flat partial head predicts at least one spurious marking layer in 521.0 test blocks per run in R and in 414.7 in SR, against 230.7 and 159.0 for the layered head. A spurious crossing layer occurs in 438.3 and 373.0 blocks, against 66.3 and 57.0. The tile mIoU over the layers with labeled positives leaves out spurious layers. On this metric, added after the control results, the layered head differs from the flat partial head by 0.002 [-0.004, 0.007] in R (p = .157) and by 0.000 [-0.007, 0.007] in SR (p = .941). Both CIs lie inside the H3a margin of 0.02. On the labeled layers of T2, the output structure thus brings no gain once both heads use partial labels. The partial-label loss does not supervise how the flat head splits the probability of a carriageway pixel with unknown markings among the five classes other than background. This freedom is one possible cause of the spurious crossings. T2 holds labeled crossings in 1 block, so only T1 can show whether these crossing predictions are false.

SR layered raises tile mIoU over R layered by 0.020 [0.011, 0.031] (Holm p = .002, r = 0.13). No layer metric rises. Surface IoU changes by -0.005 [-0.010, 0.000], and line F1 at 3 px changes by -0.010 [-0.018, -0.004]. The gain in tile mIoU comes from fewer spurious markings. A marking layer with predicted positives and no labeled positives has an IoU of 0, which enters the tile mIoU. Labeled markings occur in 51 of the 800 test blocks. SR layered predicts at least one spurious marking layer in 159.0 test blocks per run, and R layered in 230.7. On T2, the tile mIoU thus rewards the absence of false marking predictions in blocks without markings. The tile mIoU over the layers with labeled positives leaves out spurious layers. On this metric, added after the results of the H3a control, SR layered differs from R layered by -0.006 [-0.012, -0.002] (unadjusted p = .006, r = -0.11). Synthetic pretraining thus raises the tile mIoU on T2 through fewer spurious markings alone. The pooled mIoU is 0.385 ± 0.026 for SR layered and 0.379 ± 0.009 for R layered. The tile mIoU of single seeds ranges from 0.329 to 0.458 for SR layered and from 0.332 to 0.401 for R layered. Over labeled layers, the seed values range from 0.376 to 0.493 and from 0.428 to 0.484. The width of each range exceeds both differences. The bootstrap CI resamples blocks and keeps the seeds fixed.

At a ground sample distance (GSD) of 30 cm, line F1 at 3 px falls by 0.030 [0.015, 0.056] (Holm p < .001, r = 0.84). The lower bound lies below the preregistered drop of 0.10, so H3c is not supported. The test pairs 84 tiles. The other 716 tiles have no line F1 in any run of one arm. The pooled line F1 at 3 px falls from 0.953 to 0.926, and the pooled line IoU falls from 0.820 to 0.454. The 30 cm model therefore places line pixels less precisely, and the tolerance of 3 px (24 cm) absorbs most of this error. At 1 px, line F1 falls by 0.048 [0.029, 0.077] in the exploratory test. The 15 cm arm reaches the highest pooled line F1 at 3 px (0.964 ± 0.010). The 30 cm arm reaches the highest tile mIoU (0.460) and predicts spurious markings in the fewest blocks (41.7). Its crop of 512 px covers a whole block of 153.6 m.

Synthetic scenes alone do not transfer to the Dutch imagery. S layered reaches a tile mIoU of 0.071 and a pooled line IoU of 0.233 ± 0.042. It predicts spurious markings in 791.0 of the 800 test blocks. Mixed batches (M) change tile mIoU by -0.093 [-0.111, -0.073] against R layered. The pooled surface IoU of M layered is 0.381 ± 0.088, against 0.497 ± 0.020 for R layered. SR layered exceeds M layered by 0.113 [0.096, 0.129].

E-B3 trains one seed per variant of the generator. The four variants reach tile mIoUs between 0.048 and 0.076, and S layered reaches 0.079 with seed 0. The three seeds of S layered range from 0.058 to 0.079. The variant without the sensor model falls below this range, 0.031 [0.025, 0.040] below seed 0 of S layered. The variants without textures, occluders, and wear lie within the range. Every E-B3 model stays below a tile mIoU of 0.08 on the real test blocks.

SAM 3 without training (E-B5) segments every layer with labeled pixels worse than R layered. Line IoU falls by 0.233 [0.158, 0.306], and arrow IoU falls by 0.276 [0.177, 0.366]. The prompt "stop line" finds no labeled stop line. The mean tile mIoU of SAM 3 still exceeds that of R layered by 0.026 [0.011, 0.041], because SAM 3 predicts spurious markings on 119 test blocks and R layered on 230.7.

T2 tests the marking layers on few blocks. Lines are labeled in 51 test blocks, arrows in 21, stop lines in 7, and crossings in 1, where the crossing label covers 24 px. Crossing IoU is 0 for every arm on T2. The val split holds crossings in 1 block and stop lines in 1 block. The checkpoint selection therefore depends on single val blocks. Over the last eight validations of R layered seed 0, the val mIoU ranges from 0.381 to 0.606, and the crossing IoU ranges from 0.033 to 0.957. A gold set with markings on municipal roads (T1) is needed for a test of the marking layers.

E-B1 to E-B4 used 20.30 of the 60 GPU-hours of Phase 5, including the pilots. The control used 3.09 GPU-hours. The sandbox checks of T1 and E-B6 and the E-B6 export used 0.33 GPU-hours. E-B5 used 0.84 GPU-hours, including 0.33 hours for its smoke check and the download of the checkpoint. A failed run of the E-B6 simulator check with rendering used 0.27 GPU-hours. Phase 5 used 24.83 GPU-hours in total (see Compute). Every arm kept three seeds.

### E-B1, E-B2, and E-B4: heads, regimes, and resolution

R trains on real blocks, S on synthetic scenes, SR on synthetic scenes and then on real blocks, and M on mixed batches. The 15 cm and 30 cm arms train R with the layered head at a coarser model GSD and are scored on the 8 cm labels. `docs/preregistration.md` defines the arms in the section on regimes and arms.

#### Test tile metrics

<!-- table: e_b: chip metrics -->
| Arm | Runs | mIoU | Surface IoU | Line F1 (3 px) | Crossing instance F1 | Stop instance F1 | Arrow instance F1 |
|---|---|---|---|---|---|---|---|
| R layered | 3 | 0.366 [0.349, 0.382] | 0.455 [0.435, 0.479] | 0.191 [0.106, 0.302] | 0.000 | 0.058 [0.022, 0.116] | 0.056 [0.024, 0.116] |
| R flat | 3 | 0.095 [0.076, 0.120] | 0.180 [0.148, 0.219] | 0.159 [0.091, 0.259] | 0.000 | 0.012 [0.004, 0.026] | 0.057 [0.025, 0.116] |
| SR layered | 3 | 0.386 [0.369, 0.403] | 0.450 [0.428, 0.476] | 0.232 [0.133, 0.347] | 0.000 | 0.043 [0.013, 0.093] | 0.063 [0.025, 0.126] |
| SR flat | 3 | 0.105 [0.089, 0.126] | 0.204 [0.173, 0.240] | 0.156 [0.088, 0.248] | 0.000 | 0.033 [0.012, 0.065] | 0.027 [0.011, 0.057] |
| S layered | 3 | 0.071 [0.060, 0.085] | 0.237 [0.214, 0.265] | 0.049 [0.026, 0.084] | 0.000 | 0.001 [0.000, 0.004] | 0.008 [0.003, 0.019] |
| M layered | 3 | 0.273 [0.253, 0.297] | 0.318 [0.290, 0.352] | 0.283 [0.166, 0.412] | 0.000 | 0.094 [0.034, 0.193] | 0.140 [0.063, 0.244] |
| R layered 15 cm | 3 | 0.432 [0.414, 0.452] | 0.475 [0.452, 0.500] | 0.325 [0.193, 0.475] | 0.000 | 0.036 [0.011, 0.114] | 0.094 [0.040, 0.189] |
| R layered 30 cm | 3 | 0.460 [0.442, 0.478] | 0.491 [0.470, 0.514] | 0.452 [0.286, 0.603] | 0.000 | 0.000 | 0.121 [0.068, 0.178] |
<!-- /table -->

#### Hypothesis tests

<!-- table: e_b: tests -->
| Hypothesis | Comparison | Metric | Check | Pairs | Dropped | Mean difference [95% CI] | Median difference | W | p (Holm) | r | Result |
|---|---|---|---|---|---|---|---|---|---|---|---|
| H3a | R layered vs R flat | mIoU | noninferiority (0.02) | 800 | 0 | 0.271 [0.251, 0.290] | 0.267 | 2242 |  | 0.99 | non-inferior |
| H3a | SR layered vs SR flat | mIoU | noninferiority (0.02) | 800 | 0 | 0.281 [0.264, 0.298] | 0.275 | 1162 |  | 0.99 | non-inferior |
| H3b | SR layered vs R layered | mIoU | superiority | 800 | 0 | 0.020 [0.011, 0.031] | 0.003 | 139571 | .002 | 0.13 | favors SR layered |
| H3c | R layered vs R layered 30 cm | Line F1 (3 px) | superiority | 84 | 716 | 0.030 [0.015, 0.056] | 0.004 | 99 | < .001 | 0.84 | favors R layered |
| H3c | R layered vs R layered 30 cm | Line F1 (3 px) | margin (0.1) | 84 | 716 | 0.030 [0.015, 0.056] | 0.004 | 99 |  | 0.84 | not shown |
<!-- /table -->

<!-- table: e_b: hypotheses -->
| Hypothesis | Comparisons | Comparisons holding | Status | Contradicted |
|---|---|---|---|---|
| H3a | 2 | 2 | supported |  |
| H3b | 1 | 1 | supported |  |
| H3c | 1 | 0 | not supported |  |
<!-- /table -->

#### Exploratory tests

<!-- table: e_b: exploratory tests -->
| Hypothesis | Comparison | Metric | Check | Pairs | Dropped | Mean difference [95% CI] | Median difference | W | p | r | Result |
|---|---|---|---|---|---|---|---|---|---|---|---|
| H3a | R layered vs R flat | mIoU | superiority | 800 | 0 | 0.271 [0.251, 0.290] | 0.267 | 2242 | < .001 | 0.99 | favors R layered |
| H3a | SR layered vs SR flat | mIoU | superiority | 800 | 0 | 0.281 [0.264, 0.298] | 0.275 | 1162 | < .001 | 0.99 | favors SR layered |
| H3b | SR layered vs R layered | mIoU over labeled layers | superiority | 800 | 0 | -0.006 [-0.012, -0.002] | -0.002 | 141697 | .006 | -0.11 | favors R layered |
|  | S layered vs R layered | mIoU | superiority | 800 | 0 | -0.295 [-0.310, -0.279] | -0.290 | 994 | < .001 | -0.99 | favors R layered |
|  | M layered vs R layered | mIoU | superiority | 800 | 0 | -0.093 [-0.111, -0.073] | -0.106 | 62930 | < .001 | -0.61 | favors R layered |
|  | SR layered vs M layered | mIoU | superiority | 800 | 0 | 0.113 [0.096, 0.129] | 0.119 | 36350 | < .001 | 0.77 | favors SR layered |
|  | R layered vs R layered 15 cm | Line F1 (3 px) | superiority | 122 | 678 | -0.004 [-0.011, 0.001] | 0.000 | 447 | .066 | -0.30 | n.s. |
|  | R layered 15 cm vs R layered 30 cm | Line F1 (3 px) | superiority | 84 | 716 | 0.035 [0.020, 0.063] | 0.012 | 40 | < .001 | 0.94 | favors R layered 15 cm |
|  | R layered vs R layered 30 cm | Line F1 (1 px) | superiority | 84 | 716 | 0.048 [0.029, 0.077] | 0.025 | 40 | < .001 | 0.94 | favors R layered |
<!-- /table -->

#### Layer differences

<!-- table: e_b: differences -->
| Comparison | Metric | Pairs | Mean difference [95% CI] |
|---|---|---|---|
| R layered vs R flat | Surface IoU | 800 | 0.275 [0.253, 0.297] |
| R layered vs R flat | Line IoU | 189 | 0.001 [-0.001, 0.004] |
| R layered vs R flat | Crossing IoU | 115 | 0.000 |
| R layered vs R flat | Stop IoU | 94 | 0.008 [-0.002, 0.030] |
| R layered vs R flat | Arrow IoU | 174 | -0.005 [-0.011, -0.001] |
| R layered vs R flat | Line F1 (3 px) | 189 | 0.002 [0.001, 0.005] |
| R layered vs R flat | Crossing instance F1 | 66 | 0.000 |
| R layered vs R flat | Stop instance F1 | 40 | 0.021 [-0.003, 0.061] |
| R layered vs R flat | Arrow instance F1 | 123 | -0.009 [-0.020, -0.004] |
| SR layered vs SR flat | Surface IoU | 800 | 0.247 [0.227, 0.268] |
| SR layered vs SR flat | Line IoU | 177 | -0.001 [-0.006, 0.006] |
| SR layered vs SR flat | Crossing IoU | 118 | 0.000 |
| SR layered vs SR flat | Stop IoU | 75 | -0.008 [-0.027, 0.002] |
| SR layered vs SR flat | Arrow IoU | 164 | -0.007 [-0.019, -0.002] |
| SR layered vs SR flat | Line F1 (3 px) | 177 | -0.002 [-0.008, 0.003] |
| SR layered vs SR flat | Crossing instance F1 | 75 | 0.000 |
| SR layered vs SR flat | Stop instance F1 | 37 | -0.025 [-0.069, 0.001] |
| SR layered vs SR flat | Arrow instance F1 | 118 | -0.008 [-0.027, -0.000] |
| SR layered vs R layered | Surface IoU | 800 | -0.005 [-0.010, 0.000] |
| SR layered vs R layered | Line IoU | 148 | -0.008 [-0.016, -0.003] |
| SR layered vs R layered | Crossing IoU | 65 | 0.000 |
| SR layered vs R layered | Stop IoU | 59 | -0.003 [-0.021, 0.008] |
| SR layered vs R layered | Arrow IoU | 125 | -0.007 [-0.025, -0.001] |
| SR layered vs R layered | Line F1 (3 px) | 148 | -0.010 [-0.018, -0.004] |
| SR layered vs R layered | Crossing instance F1 | 35 | 0.000 |
| SR layered vs R layered | Stop instance F1 | 26 | -0.026 [-0.091, 0.012] |
| SR layered vs R layered | Arrow instance F1 | 88 | -0.004 [-0.024, 0.005] |
<!-- /table -->

#### Spurious markings

Each count gives the test blocks per run, averaged over the seeds, where a marking layer holds predicted positives and no labeled positives. The count was added after the results.

<!-- table: e_b: spurious markings -->
| Arm | Runs | Tiles | Line | Crossing | Stop | Arrow | Any marking layer |
|---|---|---|---|---|---|---|---|
| R layered | 3 | 800 | 106.3 | 66.3 | 50.7 | 129.7 | 230.7 |
| R flat | 3 | 800 | 146.0 | 142.7 | 136.7 | 141.7 | 271.7 |
| SR layered | 3 | 800 | 62.3 | 57.0 | 47.3 | 69.3 | 159.0 |
| SR flat | 3 | 800 | 142.7 | 261.7 | 89.3 | 254.0 | 403.0 |
| S layered | 3 | 800 | 736.0 | 693.7 | 667.7 | 727.3 | 791.0 |
| M layered | 3 | 800 | 53.7 | 36.0 | 34.3 | 37.7 | 107.7 |
| R layered 15 cm | 3 | 800 | 45.3 | 17.0 | 4.7 | 47.3 | 92.0 |
| R layered 30 cm | 3 | 800 | 27.3 | 7.7 | 4.7 | 11.3 | 41.7 |
<!-- /table -->

#### Pooled metrics

<!-- table: e_b: pooled metrics -->
| Arm | Target | Runs | mIoU | Surface IoU | Line IoU | Crossing IoU | Stop IoU | Arrow IoU | Line F1 (1 px) | Line F1 (3 px) | Crossing instance F1 | Stop instance F1 | Arrow instance F1 | Mean tile mIoU |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R layered | val | 3 | 0.603 ± 0.010 | 0.551 ± 0.029 | 0.900 ± 0.006 | 0.746 ± 0.326 | 0.249 ± 0.377 | 0.572 ± 0.040 | 0.964 ± 0.003 | 0.979 ± 0.003 | 0.167 ± 0.289 | 0.222 ± 0.385 | 0.558 ± 0.012 | 0.436 ± 0.037 |
| R layered | test | 3 | 0.379 ± 0.009 | 0.497 ± 0.020 | 0.820 ± 0.027 | 0.000 ± 0.000 | 0.220 ± 0.052 | 0.357 ± 0.048 | 0.935 ± 0.011 | 0.953 ± 0.011 | 0.000 ± 0.000 | 0.330 ± 0.051 | 0.312 ± 0.044 | 0.366 ± 0.034 |
| R flat | val | 3 | 0.473 ± 0.071 | 0.311 ± 0.009 | 0.890 ± 0.009 | 0.352 ± 0.245 | 0.238 ± 0.209 | 0.573 ± 0.089 | 0.958 ± 0.007 | 0.973 ± 0.008 | 0.030 ± 0.052 | 0.254 ± 0.226 | 0.584 ± 0.074 | 0.141 ± 0.006 |
| R flat | test | 3 | 0.299 ± 0.019 | 0.279 ± 0.017 | 0.783 ± 0.039 | 0.000 ± 0.000 | 0.081 ± 0.048 | 0.352 ± 0.076 | 0.907 ± 0.027 | 0.924 ± 0.028 | 0.000 ± 0.000 | 0.173 ± 0.129 | 0.309 ± 0.040 | 0.095 ± 0.003 |
| SR layered | val | 3 | 0.476 ± 0.036 | 0.543 ± 0.042 | 0.886 ± 0.014 | 0.244 ± 0.172 | 0.160 ± 0.072 | 0.546 ± 0.134 | 0.960 ± 0.003 | 0.976 ± 0.003 | 0.000 ± 0.000 | 0.142 ± 0.056 | 0.551 ± 0.146 | 0.422 ± 0.068 |
| SR layered | test | 3 | 0.385 ± 0.026 | 0.498 ± 0.042 | 0.824 ± 0.022 | 0.000 ± 0.000 | 0.163 ± 0.032 | 0.439 ± 0.159 | 0.935 ± 0.011 | 0.953 ± 0.011 | 0.000 ± 0.000 | 0.323 ± 0.025 | 0.405 ± 0.166 | 0.386 ± 0.066 |
| SR flat | val | 3 | 0.403 ± 0.023 | 0.334 ± 0.003 | 0.886 ± 0.019 | 0.064 ± 0.053 | 0.294 ± 0.115 | 0.435 ± 0.050 | 0.956 ± 0.004 | 0.971 ± 0.002 | 0.000 ± 0.000 | 0.436 ± 0.289 | 0.428 ± 0.087 | 0.160 ± 0.016 |
| SR flat | test | 3 | 0.296 ± 0.004 | 0.297 ± 0.010 | 0.774 ± 0.028 | 0.000 ± 0.000 | 0.141 ± 0.028 | 0.268 ± 0.063 | 0.900 ± 0.023 | 0.916 ± 0.024 | 0.000 ± 0.000 | 0.250 ± 0.065 | 0.222 ± 0.065 | 0.105 ± 0.013 |
| S layered | val | 3 | 0.114 ± 0.011 | 0.245 ± 0.022 | 0.311 ± 0.028 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.017 ± 0.010 | 0.510 ± 0.060 | 0.531 ± 0.063 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.011 ± 0.007 | 0.083 ± 0.011 |
| S layered | test | 3 | 0.097 ± 0.013 | 0.222 ± 0.020 | 0.233 ± 0.042 | 0.000 ± 0.000 | 0.005 ± 0.005 | 0.022 ± 0.003 | 0.395 ± 0.075 | 0.407 ± 0.077 | 0.000 ± 0.000 | 0.011 ± 0.012 | 0.013 ± 0.001 | 0.071 ± 0.011 |
| M layered | val | 3 | 0.526 ± 0.016 | 0.413 ± 0.085 | 0.863 ± 0.020 | 0.570 ± 0.290 | 0.209 ± 0.161 | 0.577 ± 0.048 | 0.958 ± 0.005 | 0.974 ± 0.005 | 0.095 ± 0.165 | 0.356 ± 0.336 | 0.587 ± 0.028 | 0.282 ± 0.109 |
| M layered | test | 3 | 0.362 ± 0.035 | 0.381 ± 0.088 | 0.782 ± 0.019 | 0.000 ± 0.000 | 0.183 ± 0.025 | 0.461 ± 0.107 | 0.929 ± 0.007 | 0.948 ± 0.007 | 0.000 ± 0.000 | 0.319 ± 0.102 | 0.391 ± 0.089 | 0.273 ± 0.125 |
| R layered 15 cm | val | 3 | 0.508 ± 0.035 | 0.596 ± 0.014 | 0.582 ± 0.012 | 0.482 ± 0.443 | 0.364 ± 0.315 | 0.517 ± 0.023 | 0.942 ± 0.001 | 0.977 ± 0.000 | 0.000 ± 0.000 | 0.378 ± 0.402 | 0.524 ± 0.028 | 0.489 ± 0.024 |
| R layered 15 cm | test | 3 | 0.370 ± 0.024 | 0.516 ± 0.025 | 0.627 ± 0.016 | 0.000 ± 0.000 | 0.206 ± 0.072 | 0.502 ± 0.115 | 0.939 ± 0.010 | 0.964 ± 0.010 | 0.000 ± 0.000 | 0.132 ± 0.021 | 0.378 ± 0.138 | 0.432 ± 0.017 |
| R layered 30 cm | val | 3 | 0.523 ± 0.019 | 0.619 ± 0.043 | 0.408 ± 0.009 | 0.980 ± 0.015 | 0.254 ± 0.158 | 0.354 ± 0.056 | 0.889 ± 0.010 | 0.946 ± 0.007 | 0.667 ± 0.577 | 0.267 ± 0.462 | 0.244 ± 0.131 | 0.503 ± 0.045 |
| R layered 30 cm | test | 3 | 0.285 ± 0.016 | 0.527 ± 0.043 | 0.454 ± 0.013 | 0.000 ± 0.000 | 0.083 ± 0.042 | 0.359 ± 0.061 | 0.880 ± 0.022 | 0.926 ± 0.016 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.187 ± 0.068 | 0.460 ± 0.045 |
<!-- /table -->

### E-B3: synthetic realism

E-B3 compares S layered seed 0 with four variants of the generator. Each variant switches one component off and trains seed 0.

#### Test tile metrics

<!-- table: e_b3: chip metrics -->
| Arm | Runs | mIoU | Surface IoU | Line F1 (3 px) | Crossing instance F1 | Stop instance F1 | Arrow instance F1 |
|---|---|---|---|---|---|---|---|
| S full | 1 | 0.079 [0.066, 0.094] | 0.248 [0.225, 0.276] | 0.051 [0.027, 0.088] | 0.000 | 0.001 [0.000, 0.006] | 0.009 [0.003, 0.022] |
| S without textures | 1 | 0.065 [0.054, 0.082] | 0.222 [0.200, 0.252] | 0.053 [0.028, 0.092] | 0.000 | 0.006 [0.002, 0.017] | 0.010 [0.004, 0.023] |
| S without occluders | 1 | 0.076 [0.064, 0.093] | 0.212 [0.189, 0.241] | 0.050 [0.026, 0.086] | 0.000 | 0.000 | 0.004 [0.002, 0.011] |
| S without sensor model | 1 | 0.048 [0.040, 0.058] | 0.176 [0.155, 0.202] | 0.044 [0.023, 0.077] | 0.000 | 0.000 | 0.004 [0.001, 0.008] |
| S without wear | 1 | 0.060 [0.052, 0.071] | 0.236 [0.216, 0.261] | 0.052 [0.027, 0.089] | 0.000 | 0.000 [0.000, 0.001] | 0.007 [0.003, 0.015] |
<!-- /table -->

#### Differences

<!-- table: e_b3: differences -->
| Comparison | Metric | Pairs | Mean difference [95% CI] |
|---|---|---|---|
| S full vs S without textures | mIoU | 800 | 0.013 [0.008, 0.021] |
| S full vs S without textures | Line F1 (3 px) | 771 | -0.004 [-0.009, -0.002] |
| S full vs S without occluders | mIoU | 800 | 0.003 [-0.002, 0.010] |
| S full vs S without occluders | Line F1 (3 px) | 766 | -0.000 [-0.004, 0.002] |
| S full vs S without sensor model | mIoU | 800 | 0.031 [0.025, 0.040] |
| S full vs S without sensor model | Line F1 (3 px) | 770 | 0.005 [0.002, 0.012] |
| S full vs S without wear | mIoU | 800 | 0.019 [0.013, 0.027] |
| S full vs S without wear | Line F1 (3 px) | 770 | -0.002 [-0.005, -0.001] |
<!-- /table -->

#### Pooled metrics

<!-- table: e_b3: pooled metrics -->
| Arm | Target | Runs | mIoU | Surface IoU | Line IoU | Crossing IoU | Stop IoU | Arrow IoU | Line F1 (1 px) | Line F1 (3 px) | Crossing instance F1 | Stop instance F1 | Arrow instance F1 | Mean tile mIoU |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S full | val | 1 | 0.126 | 0.260 | 0.341 | 0.000 | 0.000 | 0.028 | 0.574 | 0.598 | 0.000 | 0.000 | 0.019 | 0.090 |
| S full | test | 1 | 0.109 | 0.237 | 0.278 | 0.000 | 0.003 | 0.025 | 0.471 | 0.486 | 0.000 | 0.006 | 0.015 | 0.079 |
| S without textures | val | 1 | 0.123 | 0.216 | 0.372 | 0.000 | 0.000 | 0.027 | 0.570 | 0.594 | 0.000 | 0.000 | 0.019 | 0.073 |
| S without textures | test | 1 | 0.111 | 0.226 | 0.278 | 0.000 | 0.020 | 0.032 | 0.449 | 0.464 | 0.000 | 0.035 | 0.017 | 0.065 |
| S without occluders | val | 1 | 0.118 | 0.232 | 0.301 | 0.042 | 0.000 | 0.013 | 0.507 | 0.525 | 0.022 | 0.000 | 0.008 | 0.093 |
| S without occluders | test | 1 | 0.089 | 0.214 | 0.207 | 0.000 | 0.000 | 0.024 | 0.382 | 0.392 | 0.000 | 0.000 | 0.011 | 0.076 |
| S without sensor model | val | 1 | 0.122 | 0.197 | 0.404 | 0.001 | 0.000 | 0.009 | 0.595 | 0.611 | 0.000 | 0.000 | 0.001 | 0.081 |
| S without sensor model | test | 1 | 0.082 | 0.171 | 0.212 | 0.000 | 0.010 | 0.015 | 0.393 | 0.403 | 0.000 | 0.000 | 0.006 | 0.048 |
| S without wear | val | 1 | 0.115 | 0.244 | 0.319 | 0.002 | 0.000 | 0.013 | 0.545 | 0.566 | 0.002 | 0.000 | 0.008 | 0.074 |
| S without wear | test | 1 | 0.094 | 0.222 | 0.232 | 0.000 | 0.001 | 0.013 | 0.410 | 0.423 | 0.000 | 0.001 | 0.007 | 0.060 |
<!-- /table -->

### Post-hoc control of H3a: flat heads with the partial-label loss

The control trains the flat head with the partial-label loss of Shi et al. (2021, Medical Image Analysis 70), so it learns from the same labels as the layered head. The preregistration (subsection "Post-hoc control of H3a") fixed the arms and the comparisons after the E-B1 results and before the first run of the control. Every comparison is exploratory and reports an unadjusted p-value. The tile mIoU over labeled layers averages the layers with labeled positives. It was added after the control results. A spurious marking layer enters the tile mIoU as an IoU of 0 and stays out of this metric.

#### Test tile metrics

<!-- table: e_b1p: chip metrics -->
| Arm | Runs | mIoU | Surface IoU | Line F1 (3 px) | Crossing instance F1 | Stop instance F1 | Arrow instance F1 |
|---|---|---|---|---|---|---|---|
| R layered | 3 | 0.366 [0.349, 0.382] | 0.455 [0.435, 0.479] | 0.191 [0.106, 0.302] | 0.000 | 0.058 [0.022, 0.116] | 0.056 [0.024, 0.116] |
| R flat | 3 | 0.095 [0.076, 0.120] | 0.180 [0.148, 0.219] | 0.159 [0.091, 0.259] | 0.000 | 0.012 [0.004, 0.026] | 0.057 [0.025, 0.116] |
| R flat partial | 3 | 0.275 [0.260, 0.292] | 0.452 [0.433, 0.475] | 0.162 [0.093, 0.262] | 0.000 | 0.024 [0.008, 0.050] | 0.059 [0.026, 0.118] |
| SR layered | 3 | 0.386 [0.369, 0.403] | 0.450 [0.428, 0.476] | 0.232 [0.133, 0.347] | 0.000 | 0.043 [0.013, 0.093] | 0.063 [0.025, 0.126] |
| SR flat | 3 | 0.105 [0.089, 0.126] | 0.204 [0.173, 0.240] | 0.156 [0.088, 0.248] | 0.000 | 0.033 [0.012, 0.065] | 0.027 [0.011, 0.057] |
| SR flat partial | 3 | 0.309 [0.295, 0.325] | 0.448 [0.428, 0.469] | 0.253 [0.150, 0.381] | 0.000 | 0.031 [0.011, 0.073] | 0.085 [0.038, 0.156] |
<!-- /table -->

#### Exploratory tests

<!-- table: e_b1p: exploratory tests -->
| Hypothesis | Comparison | Metric | Check | Pairs | Dropped | Mean difference [95% CI] | Median difference | W | p | r | Result |
|---|---|---|---|---|---|---|---|---|---|---|---|
|  | R layered vs R flat partial | mIoU | superiority | 800 | 0 | 0.091 [0.082, 0.100] | 0.084 | 28769 | < .001 | 0.82 | favors R layered |
|  | R layered vs R flat partial | mIoU over labeled layers | superiority | 800 | 0 | 0.002 [-0.004, 0.007] | 0.003 | 150559 | .157 | 0.06 | n.s. |
|  | SR layered vs SR flat partial | mIoU | superiority | 800 | 0 | 0.077 [0.067, 0.086] | 0.065 | 43742 | < .001 | 0.73 | favors SR layered |
|  | SR layered vs SR flat partial | mIoU over labeled layers | superiority | 800 | 0 | 0.000 [-0.007, 0.007] | 0.001 | 159314 | .941 | -0.00 | n.s. |
|  | R flat partial vs R flat | mIoU | superiority | 800 | 0 | 0.179 [0.164, 0.194] | 0.176 | 8499 | < .001 | 0.95 | favors R flat partial |
|  | R flat partial vs R flat | mIoU over labeled layers | superiority | 800 | 0 | 0.271 [0.249, 0.292] | 0.281 | 1931 | < .001 | 0.99 | favors R flat partial |
|  | SR flat partial vs SR flat | mIoU | superiority | 800 | 0 | 0.204 [0.187, 0.221] | 0.195 | 6277 | < .001 | 0.96 | favors SR flat partial |
|  | SR flat partial vs SR flat | mIoU over labeled layers | superiority | 800 | 0 | 0.243 [0.220, 0.266] | 0.246 | 6571 | < .001 | 0.96 | favors SR flat partial |
<!-- /table -->

#### Differences

<!-- table: e_b1p: differences -->
| Comparison | Metric | Pairs | Mean difference [95% CI] |
|---|---|---|---|
| R layered vs R flat partial | Surface IoU | 800 | 0.003 [-0.003, 0.009] |
| R layered vs R flat partial | Line IoU | 197 | -0.007 [-0.013, -0.003] |
| R layered vs R flat partial | Crossing IoU | 136 | 0.000 |
| R layered vs R flat partial | Stop IoU | 95 | 0.005 [-0.001, 0.027] |
| R layered vs R flat partial | Arrow IoU | 187 | -0.005 [-0.012, -0.001] |
| R layered vs R flat partial | Line F1 (3 px) | 197 | -0.003 [-0.009, -0.001] |
| R layered vs R flat partial | Crossing instance F1 | 74 | 0.000 |
| R layered vs R flat partial | Stop instance F1 | 33 | 0.009 [-0.013, 0.045] |
| R layered vs R flat partial | Arrow instance F1 | 111 | -0.015 [-0.030, -0.007] |
| SR layered vs SR flat partial | Surface IoU | 800 | 0.003 [-0.005, 0.009] |
| SR layered vs SR flat partial | Line IoU | 131 | -0.006 [-0.017, 0.002] |
| SR layered vs SR flat partial | Crossing IoU | 117 | 0.000 |
| SR layered vs SR flat partial | Stop IoU | 73 | -0.003 [-0.015, 0.003] |
| SR layered vs SR flat partial | Arrow IoU | 114 | -0.011 [-0.025, -0.004] |
| SR layered vs SR flat partial | Line F1 (3 px) | 131 | -0.005 [-0.016, 0.001] |
| SR layered vs SR flat partial | Crossing instance F1 | 68 | 0.000 |
| SR layered vs SR flat partial | Stop instance F1 | 41 | -0.022 [-0.059, -0.000] |
| SR layered vs SR flat partial | Arrow instance F1 | 81 | -0.017 [-0.036, -0.006] |
<!-- /table -->

#### Spurious markings

<!-- table: e_b1p: spurious markings -->
| Arm | Runs | Tiles | Line | Crossing | Stop | Arrow | Any marking layer |
|---|---|---|---|---|---|---|---|
| R layered | 3 | 800 | 106.3 | 66.3 | 50.7 | 129.7 | 230.7 |
| R flat | 3 | 800 | 146.0 | 142.7 | 136.7 | 141.7 | 271.7 |
| R flat partial | 3 | 800 | 151.3 | 438.3 | 116.7 | 161.7 | 521.0 |
| SR layered | 3 | 800 | 62.3 | 57.0 | 47.3 | 69.3 | 159.0 |
| SR flat | 3 | 800 | 142.7 | 261.7 | 89.3 | 254.0 | 403.0 |
| SR flat partial | 3 | 800 | 60.0 | 373.0 | 86.3 | 84.0 | 414.7 |
<!-- /table -->

#### Pooled metrics

<!-- table: e_b1p: pooled metrics -->
| Arm | Target | Runs | mIoU | Surface IoU | Line IoU | Crossing IoU | Stop IoU | Arrow IoU | Line F1 (1 px) | Line F1 (3 px) | Crossing instance F1 | Stop instance F1 | Arrow instance F1 | Mean tile mIoU |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R layered | val | 3 | 0.603 ± 0.010 | 0.551 ± 0.029 | 0.900 ± 0.006 | 0.746 ± 0.326 | 0.249 ± 0.377 | 0.572 ± 0.040 | 0.964 ± 0.003 | 0.979 ± 0.003 | 0.167 ± 0.289 | 0.222 ± 0.385 | 0.558 ± 0.012 | 0.436 ± 0.037 |
| R layered | test | 3 | 0.379 ± 0.009 | 0.497 ± 0.020 | 0.820 ± 0.027 | 0.000 ± 0.000 | 0.220 ± 0.052 | 0.357 ± 0.048 | 0.935 ± 0.011 | 0.953 ± 0.011 | 0.000 ± 0.000 | 0.330 ± 0.051 | 0.312 ± 0.044 | 0.366 ± 0.034 |
| R flat | val | 3 | 0.473 ± 0.071 | 0.311 ± 0.009 | 0.890 ± 0.009 | 0.352 ± 0.245 | 0.238 ± 0.209 | 0.573 ± 0.089 | 0.958 ± 0.007 | 0.973 ± 0.008 | 0.030 ± 0.052 | 0.254 ± 0.226 | 0.584 ± 0.074 | 0.141 ± 0.006 |
| R flat | test | 3 | 0.299 ± 0.019 | 0.279 ± 0.017 | 0.783 ± 0.039 | 0.000 ± 0.000 | 0.081 ± 0.048 | 0.352 ± 0.076 | 0.907 ± 0.027 | 0.924 ± 0.028 | 0.000 ± 0.000 | 0.173 ± 0.129 | 0.309 ± 0.040 | 0.095 ± 0.003 |
| R flat partial | val | 3 | 0.481 ± 0.037 | 0.528 ± 0.012 | 0.903 ± 0.009 | 0.018 ± 0.023 | 0.333 ± 0.185 | 0.621 ± 0.052 | 0.964 ± 0.002 | 0.979 ± 0.001 | 0.000 ± 0.000 | 0.389 ± 0.192 | 0.637 ± 0.094 | 0.360 ± 0.047 |
| R flat partial | test | 3 | 0.353 ± 0.009 | 0.484 ± 0.008 | 0.816 ± 0.007 | 0.000 ± 0.000 | 0.111 ± 0.035 | 0.353 ± 0.025 | 0.929 ± 0.002 | 0.946 ± 0.002 | 0.000 ± 0.000 | 0.245 ± 0.038 | 0.314 ± 0.055 | 0.275 ± 0.051 |
| SR layered | val | 3 | 0.476 ± 0.036 | 0.543 ± 0.042 | 0.886 ± 0.014 | 0.244 ± 0.172 | 0.160 ± 0.072 | 0.546 ± 0.134 | 0.960 ± 0.003 | 0.976 ± 0.003 | 0.000 ± 0.000 | 0.142 ± 0.056 | 0.551 ± 0.146 | 0.422 ± 0.068 |
| SR layered | test | 3 | 0.385 ± 0.026 | 0.498 ± 0.042 | 0.824 ± 0.022 | 0.000 ± 0.000 | 0.163 ± 0.032 | 0.439 ± 0.159 | 0.935 ± 0.011 | 0.953 ± 0.011 | 0.000 ± 0.000 | 0.323 ± 0.025 | 0.405 ± 0.166 | 0.386 ± 0.066 |
| SR flat | val | 3 | 0.403 ± 0.023 | 0.334 ± 0.003 | 0.886 ± 0.019 | 0.064 ± 0.053 | 0.294 ± 0.115 | 0.435 ± 0.050 | 0.956 ± 0.004 | 0.971 ± 0.002 | 0.000 ± 0.000 | 0.436 ± 0.289 | 0.428 ± 0.087 | 0.160 ± 0.016 |
| SR flat | test | 3 | 0.296 ± 0.004 | 0.297 ± 0.010 | 0.774 ± 0.028 | 0.000 ± 0.000 | 0.141 ± 0.028 | 0.268 ± 0.063 | 0.900 ± 0.023 | 0.916 ± 0.024 | 0.000 ± 0.000 | 0.250 ± 0.065 | 0.222 ± 0.065 | 0.105 ± 0.013 |
| SR flat partial | val | 3 | 0.456 ± 0.017 | 0.530 ± 0.018 | 0.895 ± 0.008 | 0.013 ± 0.010 | 0.222 ± 0.133 | 0.621 ± 0.041 | 0.962 ± 0.006 | 0.978 ± 0.006 | 0.000 ± 0.000 | 0.337 ± 0.210 | 0.598 ± 0.084 | 0.356 ± 0.048 |
| SR flat partial | test | 3 | 0.383 ± 0.020 | 0.484 ± 0.018 | 0.837 ± 0.023 | 0.000 ± 0.000 | 0.140 ± 0.010 | 0.454 ± 0.075 | 0.940 ± 0.011 | 0.957 ± 0.010 | 0.000 ± 0.000 | 0.299 ± 0.070 | 0.406 ± 0.054 | 0.309 ± 0.060 |
<!-- /table -->

### Gold test set T1

T1 repeats every comparison of T2 as an exploratory test (`configs/matrix/t1_nl.yaml` and `configs/matrix/t1_ch.yaml`). Every test reports an unadjusted p-value, and every tile forms its own bootstrap group. The models predict each tile in one pass of 512 px. The comparisons of the post-hoc control and the tile mIoU over labeled layers follow the preregistered comparisons. The annotation by the user is pending, so the tables are empty.

#### Dutch tiles: tile metrics

<!-- table: t1_nl: chip metrics -->
<!-- /table -->

#### Dutch tiles: exploratory tests

<!-- table: t1_nl: exploratory tests -->
<!-- /table -->

#### Dutch tiles: layer differences

<!-- table: t1_nl: differences -->
<!-- /table -->

#### Dutch tiles: spurious markings

<!-- table: t1_nl: spurious markings -->
<!-- /table -->

#### Dutch tiles: pooled metrics

<!-- table: t1_nl: pooled metrics -->
<!-- /table -->

#### Swiss tiles: tile metrics

<!-- table: t1_ch: chip metrics -->
<!-- /table -->

#### Swiss tiles: exploratory tests

<!-- table: t1_ch: exploratory tests -->
<!-- /table -->

#### Swiss tiles: layer differences

<!-- table: t1_ch: differences -->
<!-- /table -->

#### Swiss tiles: spurious markings

<!-- table: t1_ch: spurious markings -->
<!-- /table -->

#### Swiss tiles: pooled metrics

<!-- table: t1_ch: pooled metrics -->
<!-- /table -->

### E-B5: SAM 3 zero-shot baseline

E-B5 follows its preregistration (`docs/preregistration.md`, subsection "E-B5: SAM 3 zero-shot baseline"). SAM 3 ran without training on the 800 test blocks of T2. R layered enters every comparison with the mean over its three seeds. Inference and metrics for both score thresholds took 1,721 s, and the run took 0.51 GPU-hours with the model load. E-B5 uses the SAM Materials of Meta under the SAM License, and section 1.b.ii of that license asks for this acknowledgement.

SAM 3 segments every layer with labeled pixels worse than R layered. At the score threshold 0.5, R layered exceeds SAM 3 in surface IoU by 0.019 [0.008, 0.031], in line IoU by 0.233 [0.158, 0.306], in stop IoU by 0.242 [0.128, 0.430], in arrow IoU by 0.276 [0.177, 0.366], and in line F1 at 3 px by 0.064 [0.033, 0.107]. The prompt "stop line" found no labeled stop or give-way line, so the stop IoU of SAM 3 is 0. Crossing IoU is 0 for every arm on T2. The pooled mIoU of SAM 3 is 0.219, and that of R layered is 0.379.

The mean tile mIoU favors SAM 3 by 0.026 [0.011, 0.041] (r = 0.17). The difference comes from the blocks without markings. A layer IoU is undefined when neither the label nor the prediction holds the layer, and tile mIoU averages the defined layers only. On a block whose label holds no marking, the tile mIoU of a model without spurious markings equals its surface IoU, and each spurious marking layer adds an IoU of 0. SAM 3 predicts spurious markings on 119 test blocks, and R layered on 230.7. Tile mIoU therefore rewards a model that predicts few markings.

The secondary threshold of 0.3 lowers the mean tile mIoU of SAM 3 to 0.320 and raises the blocks with spurious markings to 347. The prompt "road marking" reaches a pooled IoU of 0.354 against the union of the marking layers at 0.5 and of 0.268 at 0.3. The comparisons on T1 wait for the annotation of T1.

#### Test tile metrics

<!-- table: e_b5: chip metrics -->
| Arm | Runs | mIoU | Surface IoU | Line F1 (3 px) | Crossing instance F1 | Stop instance F1 | Arrow instance F1 |
|---|---|---|---|---|---|---|---|
| R layered | 3 | 0.366 [0.349, 0.382] | 0.455 [0.435, 0.479] | 0.191 [0.106, 0.302] | 0.000 | 0.058 [0.022, 0.116] | 0.056 [0.024, 0.116] |
| SAM 3 | 1 | 0.392 [0.376, 0.408] | 0.436 [0.417, 0.458] | 0.310 [0.190, 0.442] | 0.000 | 0.000 | 0.184 [0.086, 0.278] |
| SAM 3 at 0.3 | 1 | 0.320 [0.306, 0.334] | 0.422 [0.408, 0.437] | 0.149 [0.083, 0.237] | 0.000 | 0.000 | 0.211 [0.104, 0.304] |
<!-- /table -->

#### Exploratory tests

<!-- table: e_b5: exploratory tests -->
| Hypothesis | Comparison | Metric | Check | Pairs | Dropped | Mean difference [95% CI] | Median difference | W | p | r | Result |
|---|---|---|---|---|---|---|---|---|---|---|---|
|  | SAM 3 vs R layered | mIoU | superiority | 800 | 0 | 0.026 [0.011, 0.041] | 0.018 | 132556 | < .001 | 0.17 | favors SAM 3 |
|  | SAM 3 vs R layered | Surface IoU | superiority | 800 | 0 | -0.019 [-0.031, -0.008] | -0.025 | 128520 | < .001 | -0.20 | favors R layered |
|  | SAM 3 vs R layered | Line IoU | superiority | 90 | 710 | -0.233 [-0.306, -0.158] | -0.239 | 0 | < .001 | -1.00 | favors R layered |
|  | SAM 3 vs R layered | Crossing IoU | superiority | 12 | 788 | 0.000 | 0.000 |  |  |  | n.s. |
|  | SAM 3 vs R layered | Stop IoU | superiority | 9 | 791 | -0.242 [-0.430, -0.128] | -0.206 | 0 | .016 | -1.00 | favors R layered |
|  | SAM 3 vs R layered | Arrow IoU | superiority | 23 | 777 | -0.276 [-0.366, -0.177] | -0.176 | 0 | < .001 | -1.00 | favors R layered |
|  | SAM 3 vs R layered | Line F1 (3 px) | superiority | 89 | 711 | -0.064 [-0.107, -0.033] | 0.000 | 111 | < .001 | -0.83 | favors R layered |
|  | SAM 3 at 0.3 vs R layered | mIoU | superiority | 800 | 0 | -0.046 [-0.062, -0.030] | -0.036 | 115127 | < .001 | -0.28 | favors R layered |
|  | SAM 3 at 0.3 vs R layered | Surface IoU | superiority | 800 | 0 | -0.033 [-0.047, -0.020] | -0.027 | 116341 | < .001 | -0.27 | favors R layered |
|  | SAM 3 at 0.3 vs R layered | Line IoU | superiority | 136 | 664 | -0.155 [-0.219, -0.093] | 0.000 | 0 | < .001 | -1.00 | favors R layered |
|  | SAM 3 at 0.3 vs R layered | Crossing IoU | superiority | 34 | 766 | 0.000 | 0.000 |  |  |  | n.s. |
|  | SAM 3 at 0.3 vs R layered | Stop IoU | superiority | 9 | 791 | -0.242 [-0.430, -0.128] | -0.206 | 0 | .016 | -1.00 | favors R layered |
|  | SAM 3 at 0.3 vs R layered | Arrow IoU | superiority | 30 | 770 | -0.162 [-0.228, -0.086] | -0.122 | 0 | < .001 | -1.00 | favors R layered |
|  | SAM 3 at 0.3 vs R layered | Line F1 (3 px) | superiority | 133 | 667 | -0.033 [-0.067, -0.015] | 0.000 | 123 | < .001 | -0.81 | favors R layered |
<!-- /table -->

#### Marking prompt

<!-- table: e_b5: marking prompt -->
| Arm | Score threshold | Target | Tiles with markings | Pooled IoU | Mean tile IoU | Inference and metrics (s) |
|---|---|---|---|---|---|---|
| SAM 3 | 0.5 | test | 185 | 0.354 | 0.111 | 1721 |
| SAM 3 at 0.3 | 0.3 | test | 417 | 0.268 | 0.048 | 1721 |
<!-- /table -->

#### Spurious markings

<!-- table: e_b5: spurious markings -->
| Arm | Runs | Tiles | Line | Crossing | Stop | Arrow | Any marking layer |
|---|---|---|---|---|---|---|---|
| R layered | 3 | 800 | 106.3 | 66.3 | 50.7 | 129.7 | 230.7 |
| SAM 3 | 1 | 800 | 85.0 | 40.0 | 2.0 | 3.0 | 119.0 |
| SAM 3 at 0.3 | 1 | 800 | 241.0 | 165.0 | 2.0 | 12.0 | 347.0 |
<!-- /table -->

#### Pooled metrics

<!-- table: e_b5: pooled metrics -->
| Arm | Target | Runs | mIoU | Surface IoU | Line IoU | Crossing IoU | Stop IoU | Arrow IoU | Line F1 (1 px) | Line F1 (3 px) | Crossing instance F1 | Stop instance F1 | Arrow instance F1 | Mean tile mIoU |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R layered | test | 3 | 0.379 ± 0.009 | 0.497 ± 0.020 | 0.820 ± 0.027 | 0.000 ± 0.000 | 0.220 ± 0.052 | 0.357 ± 0.048 | 0.935 ± 0.011 | 0.953 ± 0.011 | 0.000 ± 0.000 | 0.330 ± 0.051 | 0.312 ± 0.044 | 0.366 ± 0.034 |
| SAM 3 | test | 1 | 0.219 | 0.460 | 0.336 | 0.000 | 0.000 | 0.301 | 0.754 | 0.822 | 0.000 | 0.000 | 0.239 | 0.392 |
| SAM 3 at 0.3 | test | 1 | 0.205 | 0.442 | 0.252 | 0.000 | 0.000 | 0.333 | 0.687 | 0.754 | 0.000 | 0.000 | 0.291 | 0.320 |
<!-- /table -->

#### Gold test set T1

The matrices `configs/matrix/e_b5_t1_nl.yaml` and `configs/matrix/e_b5_t1_ch.yaml` repeat the comparisons of E-B5 on the Dutch and the Swiss tiles of T1. Every tile forms its own bootstrap group.

#### Dutch tiles of T1: tile metrics

<!-- table: e_b5_t1_nl: chip metrics -->
<!-- /table -->

#### Dutch tiles of T1: exploratory tests

<!-- table: e_b5_t1_nl: exploratory tests -->
<!-- /table -->

#### Dutch tiles of T1: spurious markings

<!-- table: e_b5_t1_nl: spurious markings -->
<!-- /table -->

#### Dutch tiles of T1: pooled metrics

<!-- table: e_b5_t1_nl: pooled metrics -->
<!-- /table -->

#### Swiss tiles of T1: tile metrics

<!-- table: e_b5_t1_ch: chip metrics -->
<!-- /table -->

#### Swiss tiles of T1: exploratory tests

<!-- table: e_b5_t1_ch: exploratory tests -->
<!-- /table -->

#### Swiss tiles of T1: spurious markings

<!-- table: e_b5_t1_ch: spurious markings -->
<!-- /table -->

#### Swiss tiles of T1: pooled metrics

<!-- table: e_b5_t1_ch: pooled metrics -->
<!-- /table -->

#### T1: marking prompt

<!-- table: e_b5_t1_nl: marking prompt -->
<!-- /table -->

### E-B6: lane-level geometry

E-B6 measures lane counts and lane widths at stations every 5 m on the OSM ways inside the T1 tiles (`configs/matrix/e_b6.yaml`, `orx.lanes`). The OSM pipeline runs netconvert, the network converter of Simulation of Urban Mobility (SUMO), on the OSM ways with its default options (`netconvert --osm-files`). The layer pipeline runs the lane model on the predicted layers of R layered, seeds 0, 1, and 2. The gold layer pipeline runs the lane model on the label rasters of T1. The reference applies the lane model to the annotated surface and lane lines. H3d is tested on the Dutch tiles over the stations with at least two reference lanes. The annotation by the user is pending, so the tables of the tests, the lane metrics, and the instances are empty.

#### Tests

<!-- table: e_b6: lane tests -->
<!-- /table -->

#### Lane metrics

<!-- table: e_b6: lane metrics -->
<!-- /table -->

#### Crossings and stop lines

<!-- table: e_b6: instances -->
<!-- /table -->

#### OpenDRIVE export

The export covers the Dutch block group `zoetermeer/5/3`. Seed 0 of R layered predicted its 9 blocks, and the lane model measured the stations of its OSM segments. netconvert wrote the SUMO network and the OpenDRIVE file. `netconvert --opendrive-files` read the OpenDRIVE file without error, and every exported edge kept its lane count.

<!-- table: e_b6: export -->
| Block group | Blocks | Segments | Measured segments | Stations with lanes | Edges | Lanes | Reimported edges | Reimported lanes | Edges with their lane count | Check |
|---|---|---|---|---|---|---|---|---|---|---|
| zoetermeer/5/3 | 9 | 132 | 82 | 653 of 873 | 213 | 253 | 213 | 253 | 213 of 213 | passed |
<!-- /table -->

#### Check in a driving simulator

The user asked for a check in the driving simulator Car Learning to Act (CARLA) after the preregistration, so it enters no hypothesis test. The client library of CARLA 1.0 reads the OpenDRIVE file without a server. For each road that carries a SUMO edge, the check counts the driving lanes of every lane section and measures their width at the middle of the section. A road keeps its lane count when every section holds as many driving lanes as its edge. In standalone mode, a CARLA server generates a world from the file, and the check repeats the comparison on the map of the server. A car then starts 0.5 m above the middle of a driving lane of the longest road. After 100 synchronous ticks of 0.05 s, the check reads the height of the car above the lane. The car counts as on the road when this height is below 1 m. Without a server, all 213 roads kept their lane count, and the largest width difference was 0.000 m. In standalone mode, CARLA 1.0 generated the world from the file in 17.2 s. Again all 213 roads kept their lane count, and the largest width difference was 0.000 m. After 100 ticks the height of the car above the lane was -0.032 m, so the car rested on the generated road. The server ran without rendering (`-nullrhi`), because the check uses no camera.

<!-- table: e_b6: carla -->
| Check | CARLA | Roads | Roads with their lane count | Largest width difference (m) | Vehicle height above lane (m) | Status |
|---|---|---|---|---|---|---|
| Client library, no server | 1.0 | 213 | 213 | 0.000 |  | passed |
| Standalone mode | 1.0 | 213 | 213 | 0.000 | -0.03 | passed |
<!-- /table -->

### Compute

<!-- table: phase5: compute -->
| Experiment | Stages | GPU-hours | CPU hours |
|---|---|---|---|
| Pilots | 3 | 0.71 | 0.00 |
| E-B1, E-B2, and E-B4 | 2 | 17.23 | 0.00 |
| E-B3 | 2 | 2.35 | 0.00 |
| H3a control | 3 | 3.09 | 0.00 |
| T1 (sandbox) | 1 | 0.26 | 0.00 |
| E-B6 export | 2 | 0.04 | 0.00 |
| E-B6 (sandbox) | 2 | 0.03 | 0.00 |
| E-B5 (smoke) | 1 | 0.33 | 0.00 |
| E-B5 | 1 | 0.51 | 0.00 |
| E-B6 (CARLA) | 4 | 0.27 | 0.30 |
| Total | 21 | 24.83 | 0.30 |
<!-- /table -->

### Deviations

1. The preregistration places the cost check after seed 0 of every `e_b` experiment. The batch ran unattended, so the check used the measured times after the batch. Seed 0 of every `e_b` experiment ended 5.43 h after the batch start, and the whole of Phase 5 used 20.30 GPU-hours. The cap of 60 GPU-hours was never reached, so every arm kept three seeds.
2. The count of spurious markings was added after the results.
3. The control of H3a was added after the E-B1 results. Its subsection of the preregistration precedes its first run. The tile mIoU over labeled layers and its exploratory test of H3b were added after the control results.
