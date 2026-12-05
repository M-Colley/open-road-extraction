# Preregistration

This file records each hypothesis and its analysis plan before the runs that test it. The commit hash of a section serves as its timestamp. Null and negative outcomes are reported with the same care as positive ones. The sections for H2a to H2e follow before the first Phase 3 run, and the sections for H3a and later follow before the first Phase 5 run.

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
