# Preregistration

This file records each hypothesis and its analysis plan before the runs that test it. The commit hash of a section serves as its timestamp. Null and negative outcomes are reported with the same care as positive ones. The section for H2a to H2e was committed before the first Phase 3 run. The sections for H3a and later follow before the first Phase 5 run.

## E-A1: reproduction (H1)

This section was committed before the first E-A1 training run. The matrix is `configs/matrix/e_a1.yaml`.

### Hypothesis

OpenStreetMap (OSM) road vectors supply the weak training labels. H1: The OSM-trained model reaches higher IoU than the DeepGlobe-trained model on every SpaceNet city and on Massachusetts. Each SpaceNet city is a SpaceNet 3 area of interest (AOI): Vegas, Paris, Shanghai, or Khartoum. Five targets therefore enter the test.

### Design

Both arms train B0 with the same recipe. B0 is DLinkNet-34 with GroupNorm and an ImageNet ResNet-34 encoder. The loss is binary cross-entropy plus Dice. The optimizer is Adam at a learning rate of 2e-4 with a plateau schedule. Each run trains for 20,000 steps of batch 8 on 512 px crops at 0.6 m and validates every 1,000 steps. Each configuration runs with seeds 0, 1, and 2.

The OSM arm has four leave-one-city-out (LOCO) configurations (`configs/exp/e_a1_osm_<city>.yaml`). Each configuration holds out one SpaceNet 3 city. It trains on the current OSM labels (`osm_now_fixed`, 3 m lines) of the five other SpaceNet AOIs, which are the three other SpaceNet 3 cities plus Moscow and Mumbai. Training chips need at least 25% valid imagery and at least 25 current OSM road ways in their zoom 15 tile. Service ways stay in the training labels, as in the road filter of the plan. Validation uses the human labels of the val blocks of the five training AOIs. The training sets hold 2,799 (Vegas held out), 3,488 (Paris), 2,907 (Shanghai), and 3,423 (Khartoum) chips.

The DeepGlobe arm has one configuration (`configs/exp/e_a1_deepglobe.yaml`). The DeepGlobe validation and test masks were never released. The 6,226 labeled tiles are therefore split by a seeded hash of the tile id into 4,981 train, 622 val, and 623 test tiles.

Each run keeps the checkpoint with the best validation IoU at threshold 0.5. Inference is a single pass on full tiles at threshold 0.5, without test-time augmentation or post-processing.

The test sets are fixed before training. Each SpaceNet city contributes every chip with at least 25% valid imagery and human labels: Vegas 939, Paris 235, Shanghai 997, and Khartoum 248 chips. The human centerlines are rasterized as 3 m lines (`human_fixed`). Massachusetts contributes its 49 test tiles. Every test set is evaluated once per final run.

All 15 runs enter the analysis. A run is repeated only after a software failure, and the repeat uses the same seed.

### Outcomes

The primary outcome is the IoU of each test tile. Pixels marked as ignore are excluded. The secondary outcomes are the pooled IoU over all tiles of a test set, relaxed completeness, correctness, and quality on skeletons at 2 m tolerance, and clDice.

### Analysis

1. Each tile's IoU is averaged over the runs of each arm. For a SpaceNet city, the OSM arm averages the three runs of the LOCO configuration that held out the city. For Massachusetts, the OSM arm averages all 12 LOCO runs. The DeepGlobe arm averages its three runs on every target.
2. A tile whose IoU is undefined in either arm is dropped. The IoU of a tile is undefined when no run of the arm finds a road pixel in the label or the prediction. The report gives the number of dropped tiles.
3. A two-sided Wilcoxon signed-rank test compares the paired tile IoU of the OSM arm and the DeepGlobe arm on each target (`scipy.stats.wilcoxon`, zero differences dropped).
4. Holm correction runs over the five targets at α = 0.05.
5. The effect size is the matched-pairs rank-biserial correlation r of the OSM minus DeepGlobe differences.
6. The 95% CI of the mean tile IoU difference comes from block-level means and a BCa bootstrap over blocks with 10,000 resamples (`scipy.stats.bootstrap`, seed 0). Blocks are zoom 15 tiles for SpaceNet chips and single tiles for Massachusetts.
7. H1 holds on a target when the Holm-adjusted p is below 0.05 and r is positive. H1 is supported when it holds on all five targets. A significant negative r contradicts H1 on its target.

### Comparison with the paper

For each target, the report lists the pooled IoU of each arm as mean and SD over runs next to the values of Bonafilia et al. (2019). The report states whether the ordering of the two arms matches the paper on each target. The descriptive results also include the OSM arm on the DeepGlobe test split, which corresponds to the DeepGlobe validation IoU of 0.565 after OSM-only training in the paper. The DeepGlobe arm on its own test split serves as the in-domain reference.

### Deviations from Bonafilia et al. (2019)

1. Data scale: each LOCO model trains on 2,799 to 3,488 chips of at most 760 px. Meta trained on about 1.8 million tiles of 2048 px.
2. Crop size: 512 px. Meta used 1024 px crops.
3. Imagery source: SpaceNet WorldView-3 chips with a per-chip 2nd to 98th percentile stretch to 8 bit, resampled to 0.6 m. Meta used zoom 15 tiles rendered at 2048 px, about 0.6 m at the equator.
4. Label dates: the OSM labels come from 2026-12-05. The imagery dates from 2015-04-13 (Khartoum) to 2018-02-13 (Moscow).
5. Training geography: five SpaceNet AOIs. Meta trained on OSM worldwide.
6. Test labels: SpaceNet centerlines rasterized as 3 m lines. The paper followed Singh et al. (2018), whose line width is unverified (open issue 2 in `docs/progress.md`).
7. DeepGlobe: the DeepGlobe arm trains on 80% of the labeled tiles, and the DeepGlobe test split is part of the original train set.
8. Compute: both arms train for 20,000 steps of batch 8, which the agreed compute budget sets.
9. Massachusetts: the OSM arm averages four LOCO models. The paper evaluated one OSM model.

## Phase 3: modernization and ablation (H2a to H2e)

This section was committed before the first Phase 3 run. It covers E-A2 to E-A5. The matrix files are in `configs/matrix/`.

### Hypotheses

RQ2 asks which components from 2021 to 2026 improve road extraction under OSM supervision, measured against human labels. Seven components (M1 to M7) switch on in the configuration of B0. The metrics cover pixels, centerlines, and graphs. The graph metric is the average path length similarity (APLS).

- H2a: A remote sensing foundation encoder outperforms the ImageNet ResNet-34.
- H2b: A topology loss increases APLS.
- H2c: Noise-aware targets and date-matched OSM labels increase IoU and relaxed F1.
- H2d: One round of self-training increases completeness and lowers correctness by at most 2 points.
- H2e: A current training recipe improves all metrics at equal compute.

### Shared design

Every Phase 3 run uses the spatial block split of the six SpaceNet AOIs. Training uses the train blocks, validation uses the val blocks, and testing uses the test blocks. Training chips need at least 25% valid imagery and at least 25 current OSM road ways in their zoom 15 tile. The training set holds 2,795 chips in 616 blocks. Validation and test chips need valid imagery and human labels. The validation set holds 483 chips in 108 blocks, and the test set holds 967 chips in 225 blocks. Validation and test labels are the human centerlines rasterized as 3 m lines (`human_fixed`).

B0 is the E-A1 model and recipe. B0 is DLinkNet-34 with GroupNorm and an ImageNet ResNet-34 encoder. The loss is binary cross-entropy plus Dice. The optimizer is Adam at a learning rate of 2e-4 with a plateau schedule. Each run trains for 20,000 optimizer steps of batch 8 on 512 px crops at 0.6 m and validates every 1,000 steps. Every run uses bf16 mixed precision. Each run keeps the checkpoint with the best validation IoU at threshold 0.5. Inference is a single pass on full chips at threshold 0.5. A component changes only the parts that its description below lists. The seeds are 0, 1, and 2.

The transformer encoders recompute their activations in the backward pass (activation checkpointing), so every run fits batch 8 without gradient accumulation. Every decoder uses GroupNorm, except in the BatchNorm check of E-A2.

Each validation or test chip yields these metrics:

1. Tile IoU of the thresholded prediction against the human label over valid pixels. It is undefined when neither holds a road pixel.
2. Relaxed completeness, correctness, and F1 on skeletons with a 2 m tolerance (Wiedemann et al., 1998). F1 is the harmonic mean of completeness and correctness. F1 is 0 when one skeleton is empty and the other is not, and it is undefined when both are empty.
3. clDice (Shit et al., 2021) of the thresholded prediction, with the conventions of F1.
4. APLS (Van Etten et al., 2018) from the CosmiQ implementation, vendored at commit 4a78807 with patches for current library versions. The ground truth graph comes from the SpaceNet centerlines of the chip, clipped to its valid imagery. The proposal graph comes from the skeleton of the thresholded prediction. Control points lie at the graph nodes and every 50 m along the edges. A control point snaps onto the other graph within 4 m. Paths shorter than 10 m are ignored. APLS is undefined for a chip without ground truth roads and 0 for an empty proposal. APLS uses the skeleton graph without M7, except in the M7 comparisons.

The secondary outcomes are the pooled IoU, the pooled completeness, correctness, F1, and quality, the pooled clDice, and the mean APLS of a split.

### Components

M1 (encoder). Four candidates replace the ResNet-34 encoder and the D-LinkNet decoder:

1. ConvNeXt-T with ImageNet-1k weights (timm `convnext_tiny.fb_in1k`) and a U-Net decoder.
2. SatlasPretrain Swin-V2-B with the single-image RGB weights for aerial imagery of the National Agriculture Imagery Program and a U-Net decoder. The weights are under the Open Data Commons Attribution License (ODC-BY).
3. DINOv2 ViT-B/14 with LVD-142M weights (Apache-2.0) and a dense prediction transformer (DPT) head. timm resamples its patch embedding to 16 px.
4. DINOv3 ViT-L/16 with SAT-493M weights (DINOv3 License) and a DPT head.

DINOv3 SAT-493M and SatlasPretrain are the remote sensing (RS) foundation encoders. The three transformer encoders train at 0.1 times the base learning rate with a layer-wise decay of 0.9 per block. ConvNeXt-T trains at the base rate, as the ResNet-34 encoder of B0 does. No encoder uses stochastic depth.

M2 (topology loss). The loss becomes binary cross-entropy plus 0.5 times Dice plus 0.5 times soft clDice (`monai.losses.SoftclDiceLoss`, 10 skeleton iterations). This is the combined loss of Shit et al. (2021) with α = 0.5. Ignored pixels are set to 0 in the prediction and the target before the clDice term.

M3 (noise-aware targets). The training labels take class-aware widths and an ignore band (`osm_now_noise`). The width of a road comes from its `width` tag, else from its `lanes` tag times the class lane width, else from the class default lanes. Pixels between the label edge and twice the half width carry no loss.

M4 (date-matched OSM). The training labels come from the OSM snapshot at the imagery date of each AOI (`osm_date_fixed`). The tile filter keeps counting current OSM ways, so the training chips stay the same. Together with M3, the labels are `osm_date_noise`.

M5 (self-training). A teacher run predicts every training chip with its own inference. The new target starts from the OSM label of the run. Teacher pixels above τ_high that lie more than 3 m from an OSM road pixel form candidate components. Each component with a skeleton of at least 30 m adds its skeleton as a road at the label half width (1.5 m). Together with M3, an added road also gets the ignore band. Pixels above τ_low that are not road in the new target are ignored. τ_low is 0.25. τ_high comes from {0.5, 0.6, 0.7, 0.8, 0.9}: the value with the highest pooled relaxed F1 between the new targets of the validation chips and their human labels. The student trains from scratch with the M6 augmentation. The teacher is the same configuration without M5, trained with the same seed.

M6 (training recipe). The optimizer is AdamW with a weight decay of 1e-4, without decay on biases, norms, and token embeddings. The learning rate warms up linearly over 500 steps and then follows a cosine decay to 0 at step 20,000. An exponential moving average of the weights with decay 0.999 (Lightning `EMAWeightAveraging`) serves validation, checkpoints, and inference. The affine scale range grows from [0.9, 1.1] to [0.75, 1.25]. It adds a Gaussian blur with σ from 0.1 to 1.5 px at probability 0.2. It adds a color jitter with brightness 0.2, contrast 0.2, saturation 0.2, and hue 0.08 at probability 0.8. Inference averages the eight flips and rotations of the D4 group (test-time augmentation) and uses MONAI Gaussian sliding-window inference over 512 px windows with an overlap of 0.5. Validation during training stays a single pass. B0 already trains in bf16. The step count, batch, and crop stay the same, so training compute stays equal. Inference compute grows eightfold.

M7 (graph post-processing). M7 runs on saved predictions without retraining. It removes spurs shorter than s, closes gaps between endpoints closer than g when the direction difference is below a and the mean probability along the gap is at least 0.1, and simplifies edges with a 1 m tolerance. The thresholds come from a grid search on validation APLS over s in {5, 10, 20} m, g in {10, 15, 25} m, and a in {20, 30, 45} degrees, separately for each configuration.

### E-A2: encoder pilot and BatchNorm check

E-A2 trains six runs with seed 0: B0, B0 with BatchNorm (the fidelity check), and B0+M1 for each of the four candidates. The candidate with the highest mean validation APLS becomes M1. M1 enters the full model F when its validation APLS exceeds that of B0. The BatchNorm run is compared with B0 descriptively. Each of the six runs is evaluated once on the test split. E-A2 results are descriptive.

### E-A3: ablation

B0+Mi denotes B0 with component Mi. F-Mi denotes F without Mi. E-A3 has these configurations:

1. B0.
2. B0+M1 to B0+M6. B0+M1 uses the selected encoder. The teacher of B0+M5 is B0.
3. F, the full model. F combines every component among M1 to M4 and M6 whose seed 0 run reaches a higher validation APLS than B0 seed 0.
4. F+M5, which adds self-training with F as the teacher.
5. F-Mi for every component Mi in F.

The final model is F+M5 when its mean validation APLS over seeds exceeds that of F, and F otherwise. E-A5 and Phase 4 use the final model. M7 runs on the saved predictions of B0, F, and the final model.

If the selected encoder is not an RS encoder, the RS candidate with the higher validation APLS also trains on the B0 recipe with seeds 1 and 2 (B0+RS). H2a is then tested on B0+RS against B0.

Stage 1 (the pilot) trains seed 0 of B0+M2 to B0+M6. B0 and B0+M1 come from E-A2. F is composed from the pilot. Stage 2 trains seeds 1 and 2 of B0 and of every add-one-in arm, and then seeds 0 to 2 of F, F+M5, and every F-Mi.

Phase 3 may use 110 GPU-hours, counted as the wall-clock time of training and evaluation on the GPU. After stage 1, the cost of the remaining runs is projected from the measured run times. If the spent plus the projected cost exceeds 110 GPU-hours, the add-one-in arms keep seed 0 only. This is the lite protocol of the plan. Otherwise every configuration runs with three seeds.

### Hypothesis tests

| Hypothesis | Comparisons | Metrics | Prediction |
|---|---|---|---|
| H2a | B0+M1 vs B0; F vs F-M1 | tile IoU, tile APLS | higher |
| H2b | B0+M2 vs B0; F vs F-M2 | tile APLS | higher |
| H2c for M3 | B0+M3 vs B0; F vs F-M3 | tile IoU, tile relaxed F1 | higher |
| H2c for M4 | B0+M4 vs B0; F vs F-M4 | tile IoU, tile relaxed F1 | higher |
| H2d | B0+M5 vs B0; F+M5 vs F | tile completeness; tile correctness | completeness higher; correctness at most 0.02 lower |
| H2e | B0+M6 vs B0; F vs F-M6 | tile IoU, tile relaxed F1, tile clDice, tile APLS | higher |

A comparison enters the analysis only when both arms exist. A leave-one-out comparison exists only for a component in F.

### Analysis

1. Each test chip's metric is averaged over the seeds of each configuration, over the runs where it is defined. A chip is dropped from a comparison when the metric is undefined in every run of either arm. The report gives the number of dropped chips.
2. A two-sided Wilcoxon signed-rank test compares the paired chip values of two arms (`scipy.stats.wilcoxon`, zero differences dropped).
3. Holm correction runs over all superiority tests of the table at α = 0.05. The family holds at most 24 tests.
4. The effect size is the matched-pairs rank-biserial correlation r.
5. The 95% CI of the mean chip difference comes from block-level means and a BCa bootstrap over blocks with 10,000 resamples (`scipy.stats.bootstrap`, seed 0). Blocks are zoom 15 tiles.
6. Correctness in H2d is a non-inferiority check. It passes when the lower bound of the 95% CI of the mean correctness difference lies above -0.02.
7. A hypothesis holds on a comparison when every listed metric shows a Holm-adjusted p below 0.05 in the predicted direction. For H2d, correctness must also pass the non-inferiority check. A hypothesis is supported when it holds on every comparison that exists. It is partially supported when it holds on at least one comparison, and it is not supported otherwise. A significant effect against the predicted direction contradicts the hypothesis on that comparison and metric.
8. Under the lite protocol, the add-one-in comparisons use seed 0 of both arms and are exploratory. The hypotheses are then tested on the leave-one-out comparisons only, and a component outside F has no confirmatory test.

The secondary analysis covers the pooled metrics, the results per AOI, the predicted road width, and the effect of M7 on APLS. They are descriptive or use exploratory tests outside the Holm family.

### E-A4: label quantity and tile filter

E-A4 trains B0 with seed 0 on 10% and 30% of the training blocks and with tile filter thresholds of 0, 10, and 50 ways. The blocks are sampled per AOI in the order of a seeded hash, so the 10% set lies inside the 30% set. B0 seed 0 provides the 100% arm and the threshold of 25 ways. The training sets hold 3,447 chips at a threshold of 0 ways, 3,067 at 10, 2,795 at 25, and 2,313 at 50. E-A4 results are descriptive, with block bootstrap CIs.

### E-A5: fine-tuning with human labels

Each seed of the final model is fine-tuned on the human labels (`human_fixed`) of 1%, 5%, and 10% of the training chips with human labels. The training split holds 3,324 chips with human labels. The blocks are sampled per AOI in the order of a seeded hash, so the smaller sets lie inside the larger ones. Fine-tuning starts from the best checkpoint with a fresh optimizer of the final recipe at 0.1 times its learning rate. It runs 2,000 steps of batch 8, validates every 200 steps, and keeps the checkpoint with the best validation IoU. A warmup, if the recipe has one, lasts 100 steps. Three fractions with three seeds give nine runs. Exploratory Wilcoxon tests compare each fraction with the final model on tile IoU and tile APLS, with Holm correction over the six tests.

### Deviations from the plan

1. APLS is implemented in Phase 3, because the E-A2 selection, H2b, H2e, and M7 need it.
2. Self-training adds a round on top of a trained configuration. A leave-one-out arm with M5 would need its own teacher for each other component. F therefore holds the training components M1 to M4 and M6, and F+M5 tests self-training on top of F.
3. F is composed by validation APLS, the metric that selects the encoder.
4. M5 draws the teacher's roads as skeleton lines at the label width and ignores teacher pixels near OSM roads. Adding raw teacher pixels would widen the labels around OSM roads.
5. The transformer encoders use activation checkpointing and a reduced learning rate with layer-wise decay. LoRA is not used.
6. The DINOv2 patch embedding is resampled from 14 px to 16 px to fit the DPT head.
7. Every decoder uses GroupNorm, including the DPT head, whose reference uses BatchNorm.
8. B0 already uses bf16, which the plan lists under M6.
9. Validation during training stays a single pass for M6, and test-time augmentation applies at evaluation.
10. E-A4 trains five runs. The 100% arm and the threshold of 25 ways are both B0 seed 0.
11. The plan does not fix the fine-tuning schedule of E-A5. This section fixes it.

## Phase 4: missing-road recovery (E-A6)

This section was committed before the first E-A6 run. E-A6 is inference only. It has no hypothesis, and its results are descriptive. The matrix file is `configs/matrix/e_a6.yaml`.

### Design

E-A6 simulates the use case of Bonafilia et al. (2019), in which the model proposes roads that OSM lacks. Part of OSM is deleted in the test blocks. The road graph of the model is then conflated against the remaining OSM.

1. Models. E-A6 uses B0 and the final model B0+M5 with seeds 0, 1, and 2 and their best checkpoints from Phase 3. F equals B0 after Phase 3. The models predict the 967 test chips with the inference of Phase 3. Their training never saw OSM in the test blocks, so the deletion leaves their predictions unchanged.
2. Graphs. The road graph of a chip is the skeleton graph of the thresholded prediction on valid pixels after M7. M7 uses the thresholds that Phase 3 tuned on validation APLS for each configuration. `orx vectorize` writes the graphs of each run to a GeoPackage.
3. OSM. E-A6 uses the current snapshot (2026-12-05) with the 14 road classes of the training labels. Both models trained on labels from this snapshot.
4. Deletion. The test region of an AOI is the union of the valid footprints of its test chips. Each stratum holds the ways of one AOI and one road class (OSM `highway` value) that intersect the test region. A deletion draws ⌊0.2 n + 0.5⌋ of the n ways of each stratum uniformly without replacement. The deletion seeds are 0, 1, and 2. The remaining OSM holds every way that the deletion did not draw, including the ways outside the test region.
5. Conflation. The candidates are the parts of the graph edges that lie farther than 5 m from every remaining way. A connected candidate piece shorter than 10 m in total is dropped. The plan prunes spurs below the same 10 m in M7.
6. Ground truth. The ground truth is the SpaceNet human centerlines of each chip, clipped to its valid imagery, as in APLS.
7. Missing roads. The missing roads are the parts of the human centerlines that lie farther than 5 m from every remaining way. A deleted road is a missing road within 5 m of a deleted way. An absent road is a missing road farther than 5 m from every way of the snapshot. Absent roads include roads that OSM lacks and OSM roads that lie more than 5 m from their human centerline.

### Outcomes

A line part within 5 m of a geometry matches it. Each outcome sums lengths over chips.

1. Precision is the candidate length that matches a human centerline over the candidate length.
2. The recall of deleted roads is the deleted road length that matches a candidate over the deleted road length. It is the primary outcome.
3. The recall of absent roads is the same ratio for absent roads.
4. The review load is the number of candidate pieces and the candidate length per square kilometre of valid test imagery.

The report also gives the recall of deleted roads per road class of the deleted way and per AOI, and precision per AOI. A deleted road within 5 m of deleted ways of two classes counts in both classes.

### Analysis

1. Each ratio pools the lengths of a model over the 967 chips, the three training seeds, and the three deletion seeds.
2. The main table gives the pooled ratio, the mean and SD of the ratios of the nine runs (training seed and deletion seed), and a 95% CI. The CI resamples zoom 15 blocks with a BCa bootstrap of 10,000 resamples (`scipy.stats.bootstrap`, seed 0). Each block contributes the sums of its chip lengths.
3. The difference between the final model and B0 gets a paired block bootstrap CI of the same kind. The comparison is exploratory and has no test.
4. The tables per road class and per AOI give pooled ratios without CIs.
5. Each run and deletion seed exports its candidates as GeoJSON in the coordinate reference system with European Petroleum Survey Group (EPSG) code 4326. RapiD and the Java OpenStreetMap editor (JOSM) open these files for review. Each candidate carries the tag `highway=road`. Nobody reviews the candidates, and nothing is uploaded to OSM.

### Deviations from the plan

1. The plan names B0 and F. F equals B0, so E-A6 uses B0 and the final model, as the Phase 3 section states for Phase 4.
2. The plan does not fix the strata, the rounding, the region of the deletion, the matching tolerance, or the minimum candidate length. This section fixes them.
3. The plan reports one recall. The deletion fixes which roads are missing only for deleted roads, so the report splits recall into deleted and absent roads.
