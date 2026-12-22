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

## Phase 5: Track B layered road features (H3a to H3c)

This section was committed before the first Phase 5 training run. It covers E-B1 to E-B4. E-B5 (SAM 3) and E-B6 (lane-level geometry, H3d) get their own subsections before their first runs. The matrix files are `configs/matrix/e_b.yaml` and `configs/matrix/e_b3.yaml`.

### Hypotheses

RQ3 asks whether imagery to layered road features (drivable surface, lane lines, crossings, stop lines, arrows) yields more accurate lane-level geometry than the OSM to SUMO path. E-B1 to E-B4 test the segmentation step.

- H3a: A multi-label layered head matches or outperforms a flat multi-class head.
- H3b: Synthetic layered pretraining followed by real fine-tuning outperforms real-only training.
- H3c: Lane-line F1 drops strongly from 8 cm to 30 cm GSD.
- H3d: Lane count and lane width errors are lower than those of `netconvert --osm-files`. E-B6 tests H3d.

### Data

The real data are the Dutch blocks of `docs/data_card.md` (section "Track B: Netherlands"). A block is 1,920 px at 8 cm. Training uses the 1,204 train blocks of Rotterdam and Hattemerbroek. Validation uses their 143 val blocks. The 800 blocks of Zoetermeer form the test split. Each label has five layers: L0 surface, L1 lane line, L2 crossing, L3 stop or give-way line, and L4 arrow. A layer pixel is 0, 1, or unknown. BGT gives the surface. Rijkswaterstaat GDR markings, refined by the image, give the marking layers. The marking layers are known off paved ground, on Rijkswaterstaat road parts, and inside GDR crossing areas and marking corridors. Paved ground elsewhere has unknown marking layers, because GDR covers Rijkswaterstaat roads only. The real labels therefore supervise and test markings almost only on motorways and their ramps.

The synthetic data are five sets of 10,000 scenes of 512 px at 8 cm with exact labels for the same five layers (`orx synth`). The set `full` uses every component of the generator. Each of the sets `no_textures`, `no_occluders`, `no_sensor`, and `no_wear` switches one component off. The scenes lie on road-free windows of the train blocks.

There are two test sets.

1. T2 holds the automatic labels of the 800 test blocks. T2 is the primary test set. Few test blocks hold marking positives: 51 hold lines, 1 holds crossings, 7 hold stop lines, and 21 hold arrows.
2. T1 is a gold set. It exists only if the user annotates it (`CLAUDE.md`, rule 8). T1 holds 60 tiles of 512 px from the test blocks and 20 tiles of SWISSIMAGE 10 cm (swisstopo) resampled to 8 cm by area interpolation. Of the 60 Dutch tiles, 20 are centered on OSM nodes of marked crossings, 20 on OSM nodes tagged `highway=traffic_signals`, `highway=stop`, or `highway=give_way`, and 20 on random points with at least 10% surface in the tile. The 20 Swiss tiles follow the same three rules in the proportions 7, 7, and 6, with random points on OSM roads of class residential or higher. Candidates are drawn in a seeded order. A tile lies inside one block and overlaps no other tile. The annotator labels every pixel of every layer. Pre-annotation uses the automatic labels only. A second annotator labels 16 of the 80 tiles, drawn with seed 0 in the proportions of the selection rules. Agreement is reported per layer as pixel IoU and Cohen's κ. The swisstopo terms are checked before the download.

T1 repeats every comparison of T2 as an exploratory test. The Dutch and the Swiss tiles are analyzed separately.

### Models and training

Every run uses a U-Net (`segmentation-models-pytorch`) with the ImageNet ResNet-34 encoder of B0 and GroupNorm. The final Track A model kept this encoder in Phase 3, so it is the best Track A encoder family. The decoder returns full resolution. The layered head has five sigmoid outputs, one per layer. The flat head has a softmax over six classes: background, surface, line, crossing, stop, and arrow. The flat target takes the first positive layer in the order arrow, stop, line, crossing, surface. A flat pixel carries no label when its class depends on an unknown layer. A flat prediction maps back to layers. Every class except background is surface, and each marking class is its own layer.

The layered loss sums the masked binary cross-entropy of each layer, soft Dice, and 0.5 times soft clDice on the line layer (`monai.losses.SoftclDiceLoss`, 10 iterations). The flat loss sums cross-entropy, the same soft Dice, and 0.5 times soft clDice on the line class. Soft Dice is computed per channel over the batch with smoothing 1. It covers the five layers or the five classes other than background, and it averages over the channels with positives in the batch. Every layer weight and every class weight is 1, as the pilots below chose.

Training follows the B0 recipe. The optimizer is Adam at a learning rate of 2e-4 with a plateau schedule on the validation loss (factor 0.2, patience 3). A run trains 20,000 steps of batch 8 on 512 px crops in bf16 with the B0 augmentations and validates every 1,000 steps. Class-uniform sampling (Zhu et al., 2019) draws half of the real crops around a marking. Such a sample picks a marking layer uniformly, then one of its points uniformly. The crop places the point in its middle half. The points are the centroids of the marking pixels of a layer in each cell of 256 px with at least 20 such pixels. The train blocks hold 3,168 line points in 187 blocks, 75 crossing points in 23 blocks, 56 stop points in 21 blocks, and 295 arrow points in 69 blocks. The other real crops are uniform windows of uniformly drawn blocks. A synthetic scene is one crop.

Each run keeps the checkpoint with the highest validation mIoU. Validation mIoU is the mean of the five layer IoUs, pooled over the real val blocks. Runs that train on synthetic scenes also validate on the real val blocks. Inference is one pass on full blocks. The layered head uses a threshold of 0.5, and the flat head uses the argmax. The seeds are 0, 1, and 2.

### Regimes and arms

Every regime trains 20,000 steps of batch 8.

1. R (real only) trains on the real train blocks.
2. S (synthetic only) trains on the `full` set.
3. SR (synthetic then real) trains 10,000 steps on the `full` set. It then trains 10,000 steps on the real blocks from the best checkpoint of the first stage with a fresh optimizer.
4. M (mixed) trains on batches of 4 real crops and 4 synthetic scenes.

E-B4 trains R with the layered head at a model GSD of 15 cm and 30 cm. The 8 cm images are resampled by area interpolation. A coarse label pixel is unknown when less than half of its area has a label. Surface and crossing take the majority of the labeled area. Line, stop, and arrow are positive when any paint falls inside the coarse pixel, so thin lines stay connected. A training crop is 512 px at the model GSD. The logits are upsampled bilinearly to 8 cm, and scoring uses the 8 cm labels.

| Arm | Head | Regime | GSD | Experiments |
|---|---|---|---|---|
| R layered | layered | R | 8 cm | `b_layers_real` |
| R flat | flat | R | 8 cm | `b_flat_real` |
| SR layered | layered | SR | 8 cm | `b_layers_synpre`, then `b_layers_synreal` |
| SR flat | flat | SR | 8 cm | `b_flat_synpre`, then `b_flat_synreal` |
| S layered | layered | S | 8 cm | `b_layers_syn` |
| M layered | layered | M | 8 cm | `b_layers_mixed` |
| R layered 15 cm | layered | R | 15 cm | `b_layers_gsd15` |
| R layered 30 cm | layered | R | 30 cm | `b_layers_gsd30` |

E-B1 uses the first four arms. E-B2 uses the four layered arms at 8 cm. E-B4 uses the three R layered arms. Each arm has three seeds. With the six first stages of SR, `e_b` holds 30 runs. E-B3 trains S layered without each of the four components with seed 0 (`e_b3`, 4 runs) and compares each run with S layered seed 0.

### Metrics

Each test tile yields these metrics over its labeled pixels. A tile is a block of T2 or a tile of T1.

1. Layer IoU of the thresholded prediction. It is undefined when neither the label nor the prediction holds a positive pixel.
2. Tile mIoU, the mean of the defined layer IoUs. It is the primary metric. Every T2 block holds surface, so tile mIoU is defined for every T2 block.
3. Line F1 at tolerances of 1 px and 3 px. F1 combines the relaxed completeness and correctness of the line skeletons (Wiedemann et al., 1998) with the conventions of Phase 3.
4. Instance F1 for crossings, stop lines, and arrows. An instance is a connected component of at least 20 px after a morphological closing with a radius of 4, 3, or 2 px. A predicted component with at least half of its pixels unlabeled is dropped. Matching is greedy and one to one at an IoU of at least 0.5. Instance F1 is undefined when neither the label nor the prediction holds an instance.

The secondary outcomes are the pooled layer IoU and F1, the mIoU of the pooled layer IoUs, the pooled line F1, the pooled instance F1, and the mean tile mIoU of each split.

### Hypothesis tests

| Hypothesis | Comparisons | Metric | Check |
|---|---|---|---|
| H3a | R layered vs R flat; SR layered vs SR flat | tile mIoU | non-inferiority with a margin of 0.02 |
| H3b | SR layered vs R layered | tile mIoU | superiority |
| H3c | R layered vs R layered 30 cm | tile line F1 at 3 px | superiority and a drop above 0.10 |

### Analysis

1. Each test tile's metric is averaged over the seeds of each arm, over the runs where it is defined. A tile is dropped from a comparison when the metric is undefined in every run of either arm. The report gives the number of dropped tiles.
2. A two-sided Wilcoxon signed-rank test compares the paired tile values (`scipy.stats.wilcoxon`, zero differences dropped). The effect size is the matched-pairs rank-biserial correlation r.
3. Holm correction runs over the superiority tests of H3b and H3c at α = 0.05. E-B6 tests H3d in a family of its own.
4. The 95% CI of the mean tile difference comes from a BCa bootstrap over blocks with 10,000 resamples (`scipy.stats.bootstrap`, seed 0). Each resample draws whole blocks and takes the mean over their tiles. A block is a group of 3 x 3 Dutch blocks (460.8 m), as in the validation split.
5. H3a holds on a comparison when the lower bound of the 95% CI of the mean tile mIoU difference lies above -0.02. H3a is supported when it holds on both comparisons and partially supported when it holds on one.
6. H3b is supported when its Holm-adjusted p lies below 0.05 and r is positive.
7. H3c is supported when its Holm-adjusted p lies below 0.05, r is positive, and the lower bound of the 95% CI of the mean drop lies above 0.10.
8. A significant effect against the predicted direction contradicts the hypothesis.

Exploratory tests report unadjusted p-values. They test the superiority of the layered head in R and SR on tile mIoU. They compare S, M, and SR layered with R layered and SR layered with M layered on tile mIoU. They compare the 15 cm arm with the 8 cm and 30 cm arms on line F1 at 3 px, and R layered with the 30 cm arm on line F1 at 1 px. Descriptive differences with CIs cover the per-layer IoU, the line F1 at 3 px, and the instance F1 of the two E-B1 head comparisons and of SR layered vs R layered. E-B3 reports the difference of each leave-one-out run from S layered seed 0 on tile mIoU and line F1 at 3 px.

### Pilots

Seven pilots with seed 0 fixed the loss weights and the crop sampling before this section. Each pilot trained 1,500 steps and validated every 500 steps. Round 1 compared median-frequency weights with unit weights under uniform crops. The median-frequency weights come from the train blocks, clipped to [0.1, 10] (`results/data_nl/frequencies.csv`). They are 0.1, 0.1, 1, 10, and 1.64 for the five layers, and 0.1, 0.1, 0.53, 10, 10, and 10 for the six flat classes. Round 2 added class-uniform sampling and the shared soft Dice. Each head takes the weights with the higher best validation mIoU. The flat pilot of round 1 with unit weights stopped at setup, because the class-uniform sampler had landed in the code and its point file did not exist yet. The table gives the best validation mIoU, its step, and the layer IoUs at that step.

| Round | Head | Weights | Best validation mIoU | Step | Surface | Line | Crossing | Stop | Arrow |
|---|---|---|---|---|---|---|---|---|---|
| 1 | layered | median frequency | 0.074 | 1,500 | 0.371 | 0.000 | 0.000 | 0.000 | 0.000 |
| 1 | layered | unit | 0.193 | 1,500 | 0.366 | 0.601 | 0.000 | 0.000 | 0.000 |
| 1 | flat | median frequency | 0.146 | 1,500 | 0.182 | 0.544 | 0.000 | 0.000 | 0.003 |
| 2 | layered | unit | 0.223 | 1,000 | 0.340 | 0.757 | 0.016 | 0.000 | 0.000 |
| 2 | flat | unit | 0.210 | 1,000 | 0.301 | 0.749 | 0.000 | 0.000 | 0.000 |
| 2 | flat | median frequency | 0.207 | 1,500 | 0.322 | 0.681 | 0.003 | 0.005 | 0.027 |

Unit weights won for both heads. For the layered head, the median-frequency weights kept the line IoU at 0. For the flat head, the difference of 0.003 is smaller than the changes between the validations of one pilot. Class-uniform sampling raised the best validation mIoU of the layered head from 0.193 to 0.223. The validation blocks hold crossings in 1 block and stop lines in 1 block, so the pilot IoUs of these layers rest on few pixels.

### Compute

Phase 5 may use 60 GPU-hours for E-B1 to E-B4. The count is the wall-clock time of the pilots, training, and evaluation on the GPU. The smoke run and the seven pilots used 0.71 GPU-hours. A pilot took 368 to 430 s. A projection from these times gives about 1 GPU-hour per run of 20,000 steps and about 32 GPU-hours for E-B1 to E-B4 with evaluation. After seed 0 of every `e_b` experiment, the remaining cost is projected from the measured run times. If the spent plus the projected cost exceeds 60 GPU-hours, M layered and R layered 15 cm keep seed 0 only, and their comparisons become descriptive.

### Deviations from the plan

1. The plan names inverse-frequency layer weights. Every weight is 1, because unit weights won the pilots for both heads. A layer weight scales the whole binary cross-entropy of a layer, and in a rare layer this term mostly counts negative pixels. The median-frequency weights therefore shrank the line layer and did not rebalance the rare layers.
2. The plan does not fix the crop sampling. Class-uniform sampling counters the rarity of markings. Crossings occur in 23 and stop lines in 21 of the 1,204 train blocks.
3. Soft Dice is the same for both heads and leaves out the background class of the flat head. The two heads share every part of the loss except the pixel term.
4. The plan pre-annotates the gold set with the trained model and SAM 3. Pre-annotation uses the automatic labels only, so the gold set does not favor a compared model.
5. The plan makes the gold set the final real evaluation. T2 is the primary test set, because the gold set depends on manual annotation by the user.
6. E-B4 resamples the 8 cm imagery to 15 cm and 30 cm, so the arms differ in GSD alone.
7. The plan does not fix the split of SR. SR spends 10,000 steps on each stage.
8. E-B3 runs in the S regime, so real fine-tuning does not mask differences in realism.
9. The plan allows a UNet or UPerNet decoder. The U-Net decoder reaches full resolution through a skip connection at stride 2, which keeps markings of 1 to 2 px.
10. The plan states H3a and H3c without thresholds. This section fixes a non-inferiority margin of 0.02 in tile mIoU for H3a and a minimum drop of 0.10 in tile line F1 at 3 px for H3c.

### Post-hoc control of H3a

This subsection was added after the E-B1 results (commit 6d00522) and before the first run of the control. The control is exploratory. In the training blocks, the flat target labels about 18% of the carriageway pixels, because a flat pixel carries no label when its class depends on an unknown layer. The H3a test therefore combines the output structure of the heads with their use of partial labels. The control trains the flat head with a partial-label loss (`loss.partial: true` in `orx.markings.FlatLoss`). Its cross-entropy term is the marginal loss of Shi et al. (2021, Medical Image Analysis 70): the negative log of the summed probabilities of the classes consistent with the known layers. A class is consistent when every layer before it in the flat order is 0 or unknown and its own layer is 1 or unknown. A carriageway pixel with unknown markings thus supervises the sum of the five classes other than background. Soft Dice and soft clDice act on the layer probabilities of the flat head with the layer masks of the layered loss. The surface probability is one minus the background probability, and each marking layer takes the probability of its class. With every layer known, the cross-entropy term equals that of the flat loss.

The arms R flat partial (`b_flat_real_partial`) and SR flat partial (`b_flat_synreal_partial`) repeat R flat and SR flat with this loss and seeds 0, 1, and 2. SR flat partial fine-tunes the first stage of SR flat, whose synthetic labels are complete. The matrix file is `configs/matrix/e_b1p.yaml`. The report compares R layered with R flat partial, SR layered with SR flat partial, and each partial arm with its flat arm on tile mIoU, with unadjusted p-values. Descriptive differences cover the layer metrics of the two head comparisons. The analysis follows the section Analysis. The control needs about 3 GPU-hours. A GPU smoke run of 300 steps took 141 s and reached a validation surface IoU of 0.333.

### Gold test set T1: annotation protocol

This section was written on 2026-12-10, after the tiles were selected and before any annotation. It fixes the details that the section Data leaves open. `orx gold` (`orx.data.gold`, `configs/data/gold.yaml`) implements every step, and `docs/annotation_guide.md` instructs the annotators.

The selection follows the section Data. The OSM data come from the VK Maps Overpass instance at `timestamp_osm_base` 2026-12-10T13:42:36Z for the Dutch area and 2026-12-10T13:44:35Z for the Swiss area. A marked crossing is a node with `highway=crossing` and `crossing=marked` or `zebra`, `crossing_ref=zebra`, or a `crossing:markings` tag other than `no`. A signal node has `highway=traffic_signals`, `stop`, or `give_way`. The Swiss area is a 4,608 m square around Winterthur, centered on (2,697,000, 1,262,000) in LV95 (EPSG:2056). Its imagery is the 2025 flight of SWISSIMAGE 10 cm. A Swiss tile lies inside one SWISSIMAGE sheet of 1 km. The random Swiss points lie on OSM roads of the classes motorway, trunk, primary, secondary, tertiary, unclassified, and residential and their links. GDAL `average` resampling weights each 10 cm pixel by its overlap with the 8 cm pixel, which is area interpolation. The second annotator labels 4 tiles of each Dutch rule and 2, 1, and 1 tiles of the Swiss crossing, signal, and random rules. These counts split 16 tiles in the proportions of the rules by largest remainders. `results/gold/tiles.csv` lists the tiles.

The annotators draw in Label Studio 1.23.2. Polygons mark the carriageway (`surface`), its holes (`not surface`), crossings (`crossing`), arrows and give-way warning triangles (`arrow`), and paint without a layer (`other marking`). Polylines follow the middle of lane lines up to 20 cm wide (`line`), wider lane lines (`wide line`), stop lines (`stop line`), and give-way rows or lines (`give way`). The Dutch tasks start from the automatic labels: the carriageway of the label raster, vectorized and simplified with a tolerance of 1 px, and the GDR markings by type. The Swiss tasks start empty.

The label raster of a tile follows the definitions of the automatic labels. L0 is the union of the surface polygons minus the holes. L2 is the union of the crossing polygons. L1, L3, and L4 are the paint inside corridors. A polyline corridor is its painted width plus 0.2 m on each side, with widths of 0.15 m for `line`, 0.5 m for `wide line` and `stop line`, and 0.8 m for `give way`. An arrow corridor is its polygon. Paint is the white top-hat of the grey image at or above max(Otsu, 20), with the threshold computed per tile and layer over its corridors and the radii of the automatic labels. Inside `other marking` polygons, the marking layers are unknown wherever they are 0. Lines, stop lines, give-way rows, and arrows off the carriageway count as other markings, and crossings count everywhere. These rules refine the statement that the annotator labels every pixel of every layer. They give T1 the layer definitions of T2.

Agreement uses the 16 tiles of both annotators. Per layer, it is the pixel IoU and Cohen's κ (`statsmodels`) over the pooled pixels, without the pixels that either annotation leaves unknown, for all tiles and per country. The first annotator's first 3 tiles form a pilot that checks the pipeline. A protocol change after the pilot is reported as a deviation, and the pilot tiles are then labeled again.

The models predict each T1 tile alone in one pass, as a 512 px crop. T1 uses the metrics of the section Metrics and the tests of the section Analysis, with two changes. Every tile forms its own bootstrap group, because the tiles do not overlap. Every test reports an unadjusted p-value, because T1 is exploratory. The Dutch and the Swiss tiles are analyzed separately.

### E-B5: SAM 3 zero-shot baseline

This subsection was written on 2026-12-10, before any E-B5 code existed and before SAM 3 ran on project data. E-B5 is an exploratory baseline without a hypothesis. It measures how well a promptable foundation model segments the five layers without training on them. The trained arms of E-B1 to E-B4 serve as the reference.

#### Model and prompts

SAM 3 (Carion et al., 2025) runs through its transformers implementation (`Sam3Model` and `Sam3Processor`) with the checkpoint `facebook/sam3` at revision 3c879f39826c, in bf16 on the GPU. The newer SAM 3.1 ships as a checkpoint for the official SAM 3 repository. Each layer has one noun-phrase prompt: "road" for L0 surface, "lane line" for L1 lane line, "crosswalk" for L2 crossing, "stop line" for L3 stop or give-way line, and "arrow marking" for L4 arrow. The plan names no phrase for L3, so E-B5 adds "stop line". The sixth prompt of the plan, "road marking", covers every marking layer. Its prediction enters one secondary metric: the IoU against the union of the marking layers. A pixel of this union is positive when any marking layer is 1, negative when every marking layer is 0, and unknown otherwise.

#### Inference

A prompt yields instance masks with scores. The layer prediction is the union of the instances with a score above 0.5, each binarized at a mask probability of 0.5. These are the defaults of the image predictor of the official SAM 3 repository. A secondary analysis repeats every metric with the score threshold 0.3, the default of `Sam3Processor.post_process_instance_segmentation`. The model resizes every input to 1,008 px. A T1 tile of 512 px therefore enters whole. A T2 block of 1,920 px enters as four windows of 960 px without overlap, because one pass would shrink the block to 1,008 px. The predictions of the windows form the block prediction. This subsection fixes every prompt, threshold, and window size, so E-B5 needs no validation block.

#### Metrics and comparisons

E-B5 reports the metrics of E-B1 to E-B4 (subsection "Metrics") on the test blocks of T2 and on the Dutch and Swiss tiles of T1. Exploratory paired comparisons set SAM 3 against R layered on tile mIoU, the five layer IoUs, and tile line F1 at 3 px. R layered enters with the mean over its three seeds, as in rule 1 of the subsection "Analysis". Each comparison reports the two-sided Wilcoxon signed-rank test with an unadjusted p-value, the matched-pairs rank-biserial correlation r, and the 95% BCa CI of the mean tile difference with 10,000 resamples and seed 0. The bootstrap groups are the groups of 3 x 3 blocks on T2 and the single tiles on T1, as in the analysis of E-B1 to E-B4 and of T1.

#### Compute and license

E-B5 runs inference on 3,200 windows of T2 and 80 tiles of T1, each with six prompts. It may use 3 GPU-hours of the Phase 5 budget. The SAM License of the checkpoint goes to `docs/model_card.md` before the run. Every label stays free of SAM 3 output, because the gold set uses the automatic labels as pre-annotations (subsection "Gold test set T1: annotation protocol").

E-B5 departs from section 7.5 of the plan in two points. It adds the prompt "stop line" for L3. It splits the T2 blocks into windows.

### E-B6: lane-level geometry (H3d)

This subsection was written on 2026-12-10, before any E-B6 code ran on project data and before the annotation of T1. E-B6 trains no model. It measures lane counts and lane widths with three pipelines, compares them with the annotation of T1, and tests H3d.

#### Pipelines

1. The OSM pipeline runs `netconvert --osm-files` with its default options (eclipse-sumo 1.29.0, the Python wheel of SUMO, Simulation of Urban Mobility). Its input is an Overpass extract of every way with a `highway` tag and its nodes. The extract covers a square around the tiles of each country with a margin of 200 m.
2. The layer pipeline runs the lane model on the predicted layers of R layered, seeds 0, 1, and 2. R layered has the highest validation line F1 at 3 px of the layered arms (0.979; R layered 15 cm 0.977, SR layered 0.976). The flat arm R flat partial of the post-hoc control reaches the same value (0.979). The models predict each tile in one pass, as in the T1 evaluation, with the threshold of the evaluation.
3. The gold layer pipeline runs the lane model on the label rasters of T1. It is exploratory. It separates the error of the lane model from the error of the predicted layers.

The plan also names a pipeline from the Track A graph with OSM tags. That pipeline takes lane counts and lane widths from the same OSM tags and defaults as netconvert. It thus equals the OSM pipeline on the H3d metrics, and E-B6 leaves it out.

#### Stations

Stations lie on the OSM ways of the classes motorway, trunk, primary, secondary, tertiary, unclassified, residential, living_street, and service and their link classes, from the same extract. They follow each way every 5 m from its first node. A station counts when it lies inside a T1 tile and at least 10 m from every junction. A junction is a node with at least three edges in the graph of these ways. The cross-section of a station runs through it perpendicular to the way, up to 20 m on each side and inside the tile. Its strip extends 6 m along the way on each side of the cross-section. Every pipeline is measured at the same stations.

#### Lane model

The lane model measures one station on a surface raster and a set of line polylines.

1. The carriageway interval is the run of surface pixels along the cross-section that contains the station, or else the nearest run within 5 m. Gaps below 0.5 m are closed first. Without such a run, the station has no carriageway.
2. The line profile gives, for each lateral offset, the length of line within 0.25 m of that offset. It counts the parts of the polylines inside the strip that run within 30 degrees of the way. The boundaries are the maxima of the profile of at least 0.6 m that lie inside the interval and at least 0.5 m apart.
3. The lanes are the gaps of at least 2.25 m between consecutive positions of the interval start, the boundaries, and the interval end. Narrower gaps, such as the strip between an edge line and the road edge, hold no lane. The lane count is the number of lanes, the lane width is their mean width, and the carriageway width is the length of the interval.

The reference applies the lane model to L0 of the annotation of annotator 1 and to its `line` and `wide line` polylines. The layer pipeline applies it to the predicted L0 and to the paths of the skeleton of the predicted L1. The gold layer pipeline applies it to L0 and to the skeleton paths of L1 of the label raster. The OSM pipeline takes the SUMO edges that netconvert builds from the station's way, per direction the edge nearest to the station. It counts the lanes of these edges that admit passenger cars or buses. Its lane width is the mean width of these lanes, and its carriageway width is their summed width.

A station enters the H3d tests when its reference carriageway ends at least 0.5 m before both ends of the cross-section and holds at least two lanes. These stations lie on marked carriageways. The lane model gives an unmarked carriageway one lane, and netconvert gives a two-way road at least one lane per direction. Stations with one reference lane enter the descriptive results only.

#### Metrics

Each station yields, per pipeline, the absolute lane count error, the lane count accuracy, the absolute lane width error, and the absolute carriageway width error against the reference. A pipeline without a carriageway at a station has no lanes and a carriageway width of 0. The lane width error is undefined where the pipeline finds no lane. The layer pipeline averages each station's metrics over its seeds with a defined value. A tile's metric is the mean over its stations with a defined value.

A crossing instance is a reference `crossing` polygon, a component of L2 as in the instance F1 of the section Metrics, or for the OSM pipeline a marked crossing node of the extract by the tag rule of the tile selection. A stop instance is a reference `stop line` or `give way` polyline, a component of L3, or for the OSM pipeline the end of a SUMO edge at a junction, at the midpoint of the ends of its lanes. Matching is greedy by centroid distance and one to one within 5 m. The metrics are the mean centroid distance of the matched pairs, the recall, and for crossings the precision.

#### Hypothesis tests

H3d is tested on the Dutch tiles. Its family holds two tests over the H3d stations: the tile lane count error and the tile lane width error of the OSM pipeline minus those of the layer pipeline. A two-sided Wilcoxon signed-rank test compares the paired tiles (`scipy.stats.wilcoxon`, zero differences dropped). The effect size is the matched-pairs rank-biserial correlation r. The 95% CI of the mean tile difference is a BCa bootstrap over tiles with 10,000 resamples (seed 0). Holm correction runs over the two tests at α = 0.05. H3d holds on a metric when its Holm-adjusted p lies below 0.05 and r is positive. H3d is supported when it holds on both metrics and partially supported when it holds on one. A significant effect against the predicted direction contradicts H3d. A test needs at least 8 tiles with H3d stations. With fewer tiles, the results are descriptive and H3d stays untested.

The Swiss tiles repeat both tests as exploratory tests with unadjusted p-values. The carriageway width error and the lane count accuracy are exploratory in both countries. The gold layer pipeline enters descriptive comparisons with the reference and with the layer pipeline. The stations with one reference lane, the crossings, and the stop instances are descriptive, with tile bootstrap CIs.

#### Export

The OpenDRIVE export covers the 3 x 3 block group of the Dutch test blocks with the most T1 tiles, the first group in sort order on ties. Seed 0 of R layered predicts the blocks of the group, each in one pass as in the T2 evaluation. The drivable OSM ways inside the group, split at junctions, form the segments. The lane model runs at the stations of each segment. A segment takes the median lane count, rounded half up, the median lane width, and the median carriageway width of its stations with lanes. A segment without such stations takes one lane per direction at the default lane width of netconvert. A way is one-way when its `oneway` tag is yes, true, 1, or -1, when it is a roundabout, or when it is a motorway or a motorway link. A two-way segment keeps at least one lane per direction, and an odd lane count gives the extra lane to the direction of the way. When a segment keeps more lanes than its stations show, its lane width is its carriageway width divided by its lane count. The nodes and segments go to netconvert as plain XML. netconvert writes the SUMO network and the OpenDRIVE file and builds the junction shapes and turn connections by its defaults. A GeoPackage holds the segments with their lanes. The export passes when `netconvert --opendrive-files` reads the OpenDRIVE file without error and every exported road keeps its lane count in the reimported network.

The export departs from section 7.6 of the plan in four points. netconvert writes the OpenDRIVE file in place of scenariogeneration, because netconvert builds junction shapes and turn connections from georeferenced edges. The check reads the file with netconvert, because esmini and the CARLA server do not install as Python packages. The OSM ways give the segments and the junctions, because the Track A models trained on SpaceNet and are untested on Dutch imagery. The lane directions follow the OSM ways and right-hand traffic, and the export leaves the predicted arrows unused.

## Additions after Phase 5 (2026-12-12)

The two subsections below were added on 2026-12-12, after the results reported in `docs/report.md` on that date and before the analyses they describe ran.

### Seed-level re-analysis

The re-analysis is post hoc. It changes no preregistered decision, and the report gives its outcomes next to the preregistered ones. The preregistered tests average each chip over the runs of an arm and treat the chips as the unit of analysis. Their CIs therefore cover the variation between test chips and leave out the variation between training runs. The re-analysis treats the training runs as the unit.

1. The comparisons are those of the sections `tests` and `exploratory` of the matrices e_a1, e_a3, e_a5, e_a7, e_b, and e_b1p. Each arm has three runs, except the OSM arm of E-A1 on Massachusetts, which pools the 12 runs of the four city models.
2. Each comparison and metric keeps the chips of its preregistered test: the chips where the run-averaged values of both arms are defined. The value of a run is the mean of its chip values over these chips, where defined.
3. Welch's t-test compares the run values of the two arms (`scipy.stats.ttest_ind` with `equal_var=False`, two-sided). The 95% CI of the difference of the arm means is the Welch interval. A comparison of two tags of the same runs (M7) uses the paired t-test over runs (`scipy.stats.ttest_rel`) and its interval.
4. The Holm families, the non-inferiority and margin checks, and the decision rules of each matrix stay as preregistered. The run-level p-values and CIs replace the Wilcoxon p-values and the block bootstrap CIs.
5. The tables give the SD of the run values of each arm.

With three runs per arm, the Welch test has about 2 to 4 degrees of freedom. It detects only differences that are large relative to the spread between runs. A result that holds at the chip level and fails at the run level is reported as dependent on the training runs.

### E-A7: human-label reference

E-A7 is exploratory and has no hypothesis. It measures how far OSM supervision falls short of human supervision on the same imagery. The arm Human labels (`p3_b0_human`) trains B0 on the human labels (`human_fixed`) of the B0 training chips. These are the training chips that pass the tile filter of 25 ways and have human labels, 2,783 of the 2,795 chips of B0 (`tile_filter.human: true`). Every other setting follows B0: DLinkNet-34 with GroupNorm, 20,000 steps of batch 8, validation every 1,000 steps on the human labels, and the checkpoint with the best validation IoU. Seeds 0, 1, and 2 give three runs. The matrix file is `configs/matrix/e_a7.yaml`.

The report gives the pooled metrics and the chip metrics of Human labels on the validation and test chips. Six Wilcoxon tests compare Human labels with B0, B0+M5, and 10% human labels on tile IoU and tile APLS, with Holm correction over the six. The analysis follows the section Analysis of Phase 3, and the seed-level re-analysis covers the six tests. The report also gives the share of the difference between B0 and Human labels that B0+M5 and 10% human labels close, from the mean chip IoU and APLS. These shares are descriptive.

The three B0 runs took 20 to 57 min each, so E-A7 needs about 1 to 3 GPU-hours. Phases 2 to 5 used 57.1 of the 250 GPU-hours.

## Addition after the run-level re-analysis (2026-12-13)

The subsection below was added on 2026-12-13, after the run-level re-analysis reported in `docs/report.md` on 2026-12-12 and before any run of E-A8 started.

### E-A8: replication of H2d

E-A8 repeats the H2d comparison with new training runs and tests it with the runs as the unit. H2d held in the chip-level tests of E-A3. In the run-level re-analysis, B0+M5 exceeded B0 in tile completeness by 0.036 (95% CI [0.015, 0.056]) with a Holm-adjusted p of .089 over three runs per arm. F is B0 (E-A3), so the comparison B0+M5 vs B0 covers both comparisons of H2d.

1. The arms are B0 (`p3_b0`) and B0+M5 (`p3_b0_m5`) with seeds 3, 4, 5, 6, 7, and 8, six runs per arm. Every setting follows E-A3. The teacher of B0+M5 with seed k is B0 with seed k. Runs go seed by seed, and B0 precedes B0+M5. The matrix file is `configs/matrix/e_a8.yaml`.
2. The value of a run is the mean of its tile completeness or tile correctness over the test chips where the run-averaged values of both arms are defined (seed-level re-analysis, item 2).
3. The confirmatory test is Welch's t-test over the six run values per arm for tile completeness (`scipy.stats.ttest_ind` with `equal_var=False`, two-sided, α = 0.05). E-A8 holds one test, so no correction applies.
4. Correctness is a non-inferiority check. It passes when the lower bound of the 95% Welch CI of the difference of the arm means lies above -0.02.
5. H2d replicates when completeness favors B0+M5 with p below 0.05 and correctness passes the non-inferiority check. H2d does not replicate otherwise. A significant completeness difference in favor of B0 contradicts H2d.
6. The chip-level analysis of E-A3 (items 1 to 7 of its Analysis) runs on the six runs per arm as a secondary analysis. Its Wilcoxon test forms a family of one.
7. An exploratory analysis pools seeds 0 to 8, nine runs per arm, with the same tests and unadjusted p-values (`configs/matrix/e_a8_pooled.yaml`). It is exploratory, because seeds 0 to 2 motivated E-A8.
8. Every run trains to its end. A failed run resumes from its last checkpoint. The analysis runs once, after all twelve runs and their evaluations finish.

The E-A3 decisions on H2d stay as reported. The report gives the E-A8 decision next to them.

We chose six runs per arm with an a priori power analysis (`statsmodels.stats.power.TTestIndPower`, two-sided, α = 0.05). The pooled SD of the E-A3 run values of completeness was 0.0078, with 0.0050 for B0+M5 and 0.0098 for B0. At the lower CI bound of 0.0154 (d = 1.99), six runs per arm give a power of 0.87, and five runs give 0.79. At the observed difference of 0.0356 (d = 4.59), the power exceeds 0.99. With six runs per arm, the test detects a difference of 0.0139 (d = 1.80) with a power of 0.80. These figures treat the SDs of three runs as known, and a larger SD between runs lowers the power. The teacher links the B0 and B0+M5 runs of a seed. The Welch test treats the arms as independent, as in the seed-level re-analysis.

The B0 and B0+M5 runs of E-A3 took 20 to 57 min each. With the pseudo labels and the evaluation, E-A8 needs about 5 to 6 GPU-hours. The project has used 59.3 of the 250 GPU-hours.

## Addition after the width analysis (2026-12-20)

The subsection below was added on 2026-12-20, after the exploratory width analysis of E-A1 in Appendix A.12 of `docs/report.md` and before any run of E-A9 started.

### E-A9: Dice term and predicted width

E-A9 is exploratory and has no hypothesis. The loss of E-A1 sums the binary cross-entropy (BCE) and the Dice loss with equal weights. E-A9 tests whether the Dice term widens the roads that the OSM arm of E-A1 predicts. At threshold 0.5, that arm predicted a median local width of 9.0 px, and the 3 m test labels measure 4.7 px with the same estimator. At threshold 0.8, its width fell to 5.2 px. If the Dice term causes the extra width, training without it narrows the roads at threshold 0.5.

1. The arm BCE only (`configs/exp/e_a9_<city>.yaml`) repeats the OSM arm of E-A1 (`e_a1_osm_<city>`) with the Dice weight set to 0 (`loss.dice: 0`). Every other setting follows E-A1: the four LOCO configurations, seeds 0, 1, and 2, 20,000 steps, and the checkpoint with the best validation IoU. The training code changed after E-A1 only through options that E-A1 leaves off. The core packages have the versions that the E-A1 runs recorded. The matrix files are `configs/matrix/e_a9.yaml` and `configs/matrix/e_a9_width.yaml`.
2. Each run is evaluated on the 3 m and the 12 m test labels of its city. The width analysis of Appendix A.12 runs on the probability maps of the 12 m evaluation with the settings of E-A1: thresholds 0.5, 0.6, 0.7, and 0.8, centerlines within 5 m, and the lane bins 1, 2, and 3 or more.
3. A pair is the BCE-only run and the E-A1 OSM run with the same city and seed, 12 pairs in total. The primary outcome is the median local width at threshold 0.5 over the skeleton pixels within 5 m of a centerline. The secondary outcome is the pooled IoU against the 3 m test labels at threshold 0.5, the IoU of Table 1 of the report.
4. A paired t-test compares the arms on each outcome (`scipy.stats.ttest_rel`, two-sided). Holm correction runs over the two tests at α = 0.05. The report gives the mean difference with its 95% CI and d_z, the mean difference divided by the SD of the differences.
5. The report also gives the widths by lane count and threshold, the shares of the probabilities above 0.7, 0.8, and 0.9, and the secondary metrics of Table A1 for both arms. These results are descriptive.
6. A pair without a width at threshold 0.5 is dropped, and the report states the count.
7. Every run trains to its end. A failed run resumes from its last checkpoint. The analysis runs once, after all twelve runs and their evaluations finish.

A difference near zero leaves the extra width unexplained by the Dice term. The pairs share the LOCO configuration and the seed, and the 12 differences are treated as independent.

E-A1 used 7.5 GPU-hours for 15 runs and their evaluations, so E-A9 needs about 6 GPU-hours. A virtual machine shared the GPU on 2026-12-20, so the runs may take longer. The project has used 71.7 of the 250 GPU-hours.

## Additions after E-A9 (2026-12-21)

The three subsections below were added on 2026-12-21, after the E-A9 results in Appendix A.13 of `docs/report.md` and before the analyses they describe ran. The analyses use existing runs and train no model. They are exploratory, and every earlier decision stays as reported.

### Thresholds tuned on validation data

Track A compared every arm at the probability threshold 0.5. E-A9 showed that the loss sets the level of the probabilities. On Vegas, the highest probability of the BCE-only runs averaged 0.518. A comparison at 0.5 therefore mixes two properties of an arm: how well its probabilities separate road from background, and how high they are. This analysis repeats the comparisons at a threshold that each run tunes on its validation tiles.

1. The tuned threshold of a run is the value among 0.01, 0.02, ..., 0.99 with the highest pooled IoU on the validation tiles of the run. The same tiles and labels selected its checkpoint. A tie goes to the lowest value. The test tiles play no part in the choice (`orx.evaluate.tune_threshold`).
2. Each run is evaluated again on its test targets with this threshold. The checkpoint, the inference, and the metrics stay the same.
3. The first analysis repeats the paired comparison of E-A9 (`configs/matrix/e_a9_tuned.yaml`). The pairs follow E-A9. The outcomes are the pooled IoU against the 3 m test labels and the median local width within 5 m of a centerline, both at the tuned threshold. Paired t-tests compare the arms over the 12 pairs, with Holm correction over the two tests at α = 0.05.
4. The checkpoints of E-A9 were selected by the validation IoU at threshold 0.5, which stayed at or below 0.161 in the BCE-only runs. The sensitivity check `configs/matrix/e_a9_tuned_last.yaml` repeats item 3 with the checkpoints of step 20,000 of both arms.
5. The second analysis repeats the tests of E-A1, E-A3, E-A5, E-A7, and E-A8 at the tuned thresholds (`configs/matrix/<name>_tuned.yaml`). The comparisons, metrics, Holm families, and decision rules stay the same, at the chip level and at the run level. The report names every decision that differs from the decision at 0.5 (`configs/matrix/tuned.yaml` joins the tests at both thresholds). The comparisons with M7 are left out, because M7 has its own tuned settings.
6. The threshold maximizes the pooled IoU. APLS, relaxed completeness, correctness, F1, and clDice are read at this threshold, and their own optimum may lie at another one.
7. The report gives the tuned thresholds per arm, mean ± SD over the runs.

For calibrated probabilities, the threshold that maximizes the F1 score equals half of the highest F1 score (Lipton et al., 2014, https://doi.org/10.1007/978-3-662-44851-9_15). The pooled IoU rises with the pooled F1 score, so both have the same optimum. We therefore expect tuned thresholds well below 0.5 for the BCE-only arm.

At this date we know the widths and skeleton counts of both E-A9 arms at the thresholds 0.1 to 0.5 (Table A42 of the report) and every metric at 0.5. The IoU of these runs at another threshold has not been computed.

### Label source and predicted width

Appendix A.13 leaves the offsets between the OSM lines and the imagery as a candidate cause of the extra width. E-A7 trained B0 on human labels. Its arm Human labels (`p3_b0_human`) and B0 (`p3_b0`) share the loss, the recipe, and the training chips, except 12 chips without human labels. Both label sets draw 3 m lines. The difference in predicted width is therefore the effect of the label source.

1. The width analysis of Appendix A.12 runs on the probability maps of the Phase 3 test chips for seeds 0, 1, and 2 of both arms, with thresholds 0.5, 0.6, 0.7, and 0.8, centerlines within 5 m, and the lane bins 1, 2, and 3 or more (`configs/matrix/e_a7_width.yaml`).
2. The primary outcome is the median local width of a run at threshold 0.5 over the skeleton pixels within 5 m of a centerline. Welch's t-test compares the three runs of each arm (`scipy.stats.ttest_ind` with `equal_var=False`, two-sided, α = 0.05). The report gives the difference with its 95% CI and d, the difference divided by the root of the mean variance of the two arms.
3. A sensitivity check repeats the test at the tuned threshold of each run (`configs/matrix/e_a7_width_tuned.yaml`). Each of the two tests is its own family.
4. The difference covers every error of the OSM labels: offsets, missing roads, and extra roads. This comparison cannot separate them.

The direction at 0.5 is known. The pooled predicted width, the road area divided by the skeleton length, was 9.87 px for B0 and 6.43 px for Human labels on these test chips.

### Offsets of the OSM lines

This analysis asks whether the offsets of the OSM lines suffice to explain the widths of the BCE-only arm. The BCE is lowest when the prediction equals the probability of a training label given the imagery. The imagery shows the road center and hides the offset of the OSM line. If a model cannot infer this offset, its best prediction at a distance from the road center is the share of the training pixels at this distance that carry a label. The share falls with the distance, so it implies a road width at every threshold.

1. The profile of the OSM labels is the share of road pixels in `osm_now_fixed` at each distance from the nearest SpaceNet centerline, in whole px up to 40 px. It covers the valid pixels of the training chips with centerlines, separately for the four LOCO configurations (`configs/matrix/e_a9_offsets.yaml`, `orx.offsets`).
2. The implied width at a threshold is twice the distance at which the profile first falls below the threshold, with linear interpolation between whole px.
3. The implied widths at 0.1, 0.2, 0.3, 0.4, and 0.5 are compared with the median local widths of the BCE-only runs at the same thresholds on the held-out city, the per-city values behind Table A42. The arm with the Dice term is shown next to them.
4. Missing OSM roads lower the profile at every distance. The full width at half maximum (FWHM), the width at half of the value at the center, depends less on them. The report gives the FWHM of the OSM labels and of the mean predicted probability around the centerlines of the test chips.
5. The same estimator measures the human labels of the training chips as a control. Their lines are 5 px wide, so their widths should lie near 5 px at every threshold.
6. The comparison is descriptive. The report gives the mean absolute difference between implied and measured widths over the five thresholds and the four configurations.

Implied widths close to the measured widths support the offsets as a sufficient explanation. Implied widths well below the measured widths leave a part of the extra width to the model. The configuration that holds out Vegas trains without the city with the smallest median offset, 1.09 m against 1.75 to 3.17 m elsewhere (`docs/data_card.md`). Its implied widths should therefore be the largest.

At this date we know the median offsets and the distance classes of the data card and the measured widths of Table A42. The profiles have not been computed.

The inference on the validation tiles and on the remaining test targets needs about 2 GPU-hours. The other steps run on the CPU. The project has used 84.1 of the 250 GPU-hours.

## Addition after the label source analysis (2026-12-22)

The subsection below was added on 2026-12-22, after the results in Appendix A.15 of `docs/report.md` and before any run of E-A10 started. The user approved six new training runs.

### E-A10: offsets against missing and extra roads

E-A10 is exploratory, and every earlier decision stays as reported. Appendix A.15 compares B0, trained on OSM labels, with the arm Human labels of E-A7. At threshold 0.5, B0 predicts roads that are 2.52 px wider. Its mean chip IoU is 0.165 lower, and its mean chip APLS is 0.200 lower. The OSM labels differ from the human labels in three ways. Their lines lie beside the human centerlines, they miss roads, and they contain extra roads. E-A10 separates the offsets from the two errors in the set of roads.

1. The design crosses two factors. The first factor is the position of the roads that both sources share: the human line or the OSM line. The second factor is the set of roads: the human set or the OSM set, which lacks the missing roads and contains the extra roads. The arms Human labels and B0 exist with seeds 0, 1, and 2. E-A10 trains the other two arms with the same seeds (`configs/matrix/e_a10.yaml`).

| Arm | Position of the shared roads | Set of roads | Training labels |
|---|---|---|---|
| Human labels | Human | Human | `human_fixed` |
| Offsets | OSM | Human | `human_offset` |
| Missing and extra roads | Human | OSM | `human_missing_extra` |
| B0 | OSM | OSM | `osm_now_fixed` |

2. Both new label sets recombine existing lines (`orx.data.label_errors`). The human lines and the current OSM lines are cut into pieces of at most 1 m. A piece is shared when the other source has a piece within 10 m whose direction differs by at most 45°. The data card measures the offsets within the same 10 m. The direction rule keeps a side street apart from the road that it joins. The set `human_offset` holds the shared OSM pieces and the human pieces without a match. The set `human_missing_extra` holds the shared human pieces and the OSM pieces without a match. The line width, the pixel grid, and the ignored pixels are those of `human_fixed`.
3. Two checks precede the training. All human pieces together must redraw `human_fixed`, and all OSM pieces together must redraw `osm_now_fixed`. The report gives the share of road pixels that differ, and the length of the shared, missing, and extra roads per city (`results/e_a10/labels.csv`).
4. The new arms change only the training labels of the arm Human labels. They share its configuration, its 2,783 training chips, and its validation tiles. Every run trains 20,000 steps, and the checkpoint has the best validation IoU. B0 trained on 12 more chips, which have no human labels.
5. The unit of the analysis is the training run, with three runs per arm. The main effect of a factor is the mean of its two differences, OSM minus human, one at each state of the other factor. Both main effects add up to the difference between B0 and Human labels, so each effect has a share of this difference. The difference between both effects equals the difference between the two new arms.
6. The primary outcome is the median local width of a run at threshold 0.5 over the skeleton pixels within 5 m of a centerline on the Phase 3 test chips, as in Appendix A.15. Three two-sided t-tests cover both main effects and their difference. They use the separate variances of the arms and the degrees of freedom of Welch and Satterthwaite (`orx.stats.contrast`). Holm correction runs over the three tests at α = 0.05.
7. The secondary outcomes are IoU and APLS. The value of a run is the mean over the test chips where the run-averaged values of all four arms are defined. The same three tests on both outcomes form a second Holm family of six tests.
8. A sensitivity check repeats items 6 and 7 at the tuned threshold of each run, with its own two families.
9. The interaction of both factors, relaxed completeness, and relaxed correctness are descriptive. The report gives them with 95% CIs and without p-values.
10. An error contributes to an outcome when its main effect has a Holm-adjusted p below 0.05. One error contributes more than the other when the test of the difference has a Holm-adjusted p below 0.05. In every other case, the report states that the question stays open and gives the CI.
11. Every run trains to its end. A failed run resumes from its last checkpoint. The analysis runs once, after all six runs and their evaluations finish.

The design has four limits. It changes missing and extra roads together, so it cannot separate them. An OSM line more than 10 m from its road counts as one missing and one extra road. An extra road is an OSM road without a human label, so it can be a real road that the annotators left out. Where one source ends along a road, the match reaches up to 10 m past the end, and the recombined lines can leave a gap of this length.

At this date we know every result of the arms Human labels and B0. The sum of both main effects is therefore known for each outcome, and the split is unknown. Neither new label set has been built. The SDs of the width over three runs are 0.19 px for Human labels and 0.55 px for B0. We simulated the three tests of item 6 with these SDs and 0.37 px for both new arms (40,000 repetitions). If the offsets cause the whole difference of 2.52 px, the test of the difference has a power of 0.98. If they cause three quarters of it, the tests have a power of 0.99 for the offsets, 0.48 for the set of roads, and 0.64 for the difference. If both factors cause half of it, each main effect has a power of 0.89. A larger SD lowers these values.

The three runs of Human labels used 2.20 GPU-hours, so E-A10 needs about 4 to 5 GPU-hours. The project has used 87.4 of the 250 GPU-hours.
