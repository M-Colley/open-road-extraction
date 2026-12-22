# Weakly Supervised Road Extraction from OpenStreetMap: An Open Reimplementation, a Preregistered Ablation, and Layered Road Features

<!-- `orx report --matrix <name>` fills every marked table of this report from `results/<name>/`. The per-run outputs are in `results/runs/`. -->

## Abstract

Road maps support humanitarian response, routing, and simulation. OpenStreetMap (OSM) lacks many roads and maps lanes only as tags. Bonafilia et al. (2019) reported that OSM-trained road segmentation models generalize better than models trained on human labels, but released no code or weights. We reimplemented this method openly, preregistered ten hypotheses, and trained 123 models on SpaceNet and 8 cm Dutch imagery. Our OSM-trained model exceeded a DeepGlobe-trained model on one of five targets. Of six training components, only self-training supported its hypothesis, and six new models per arm replicated this. At tuned thresholds, it mainly raised correctness. Human labels of the same chips raised IoU by 0.165, and fine-tuning on 10% of them closed 64% of this difference. The final model recovered 74% of deleted road length and 21% of length absent from OSM. A layered head exceeded a flat head by over 0.27 mIoU, mostly through partial labels.

## 1 Introduction

Humanitarian response, routing, and traffic simulation depend on road maps. OSM is an open map that volunteers create and edit (Haklay & Weber, 2008). Barrington-Leigh and Millard-Ball (2017) estimated that the OSM road map is more than 80% complete, with large differences between countries. OSM further stores a road as a centerline with tags, so lane geometry is missing even where the road exists. Road extraction from overhead imagery could close both gaps.

Bonafilia et al. (2019) used OSM itself as training data. They trained a DLinkNet-34 (Zhou et al., 2018) on about 1.8 million zoom 15 tiles labeled with rasterized OSM roads. Tiles with fewer than 25 mapped roads were discarded, because sparsely mapped tiles often contain only major roads. Their OSM-trained model reached a higher IoU than a model trained on the human labels of DeepGlobe (Demir et al., 2018) on four SpaceNet cities (Van Etten et al., 2018) and on the Massachusetts roads (Mnih, 2013). Meta released the predicted roads to the OSM community. The model code and the weights remained unreleased.

Three questions therefore remain open. First, the OSM advantage has, to our knowledge, not been reproduced with open code and open data. Second, encoders, losses, and training schemes from 2021 to 2026 were developed with human labels, and their effect under OSM supervision is unknown. Third, driving simulation and lane-level navigation need lane lines, crossings, stop lines, and arrows, which OSM records at most as tags. Open aerial imagery at 8 to 10 cm and national open data now provide the resolution and the labels for such layers in some countries.

We built an open reimplementation and ran two tracks of experiments. Track A reproduces the comparison of Bonafilia et al. (2019) on SpaceNet with 15 runs (E-A1). It then tests six training components and one graph post-processing step with 41 runs (E-A2 to E-A5), and it measures the recovery of roads that OSM lacks (E-A6). A reference arm trains the same model on human labels with 3 runs (E-A7). Track B extracts five layers of road features from 8 cm Dutch aerial imagery with 40 runs (E-B1 to E-B4 and a post-hoc control). Its labels come from national open data and from synthetic scenes. Track B further compares the trained models with the Segment Anything Model 3 (SAM 3) without training (E-B5). It also converts the layers into lane-level networks for the traffic simulator Simulation of Urban MObility (SUMO) and the OpenDRIVE format (E-B6). We preregistered every hypothesis before the first run of its experiment. A post-hoc re-analysis repeated the tests with the training runs as the unit of analysis. Three research questions guided the work:

- RQ1: Does an open reimplementation trained on OSM labels reproduce the generalization advantage over a DeepGlobe-trained model?
- RQ2: Which components from 2021 to 2026 improve road extraction under OSM supervision, measured against human labels?
- RQ3: Does imagery to layered road features (drivable surface, lane lines, crosswalks, stop lines, arrows) yield more accurate lane-level geometry than the OSM to SUMO path?

The OSM advantage held on one of five targets, so H1 was not supported. Of the six training components, only self-training supported its hypothesis, and a preregistered replication confirmed it at the threshold 0.5. Fine-tuning on few human labels gave the largest gains of Track A. The recall of roads absent from OSM was about a quarter of the recall of deleted OSM roads. The layered head outperformed the flat head, mostly through its use of partial labels. This work contributes (1) an open reimplementation of Bonafilia et al. (2019) with code, configurations, per-run results, and a preregistration under the Apache-2.0 license and (2) preregistered tests of ten hypotheses with a post-hoc re-analysis at the level of training runs. It further contributes (3) evidence that OSM deletion experiments overstate the recall of roads missing from OSM and (4) a pipeline from aerial imagery to layered road features and OpenDRIVE with a synthetic scene generator.

## 2 Related Work

### 2.1 Road Extraction from Overhead Imagery

Most road extraction methods segment road pixels and convert the mask into a graph. D-LinkNet won the road challenge of DeepGlobe 2018 (Demir et al., 2018; zlckanata, 2018) with a pretrained ResNet encoder (He et al., 2016), a LinkNet decoder (Chaurasia & Culurciello, 2017), and dilated convolutions in its center block (Zhou et al., 2018). Batra et al. (2019) improved road connectivity by learning the orientation of road segments jointly with their segmentation. Graph-based methods construct the road graph directly. RoadTracer grows the graph by an iterative search that a convolutional neural network guides (Bastani et al., 2018). Sat2Graph encodes the graph as a tensor that a segmentation network predicts (He et al., 2020), and SAM-Road adapts a promptable segmentation model to predict road graphs (Hetang et al., 2024).

Evaluation follows both views. SpaceNet released labeled satellite imagery with road centerlines and a challenge series (Van Etten et al., 2018). Its graph metric, the Average Path Length Similarity (APLS), compares shortest paths between the predicted and the reference graph. Pixel IoU and the relaxed completeness and correctness of Wiedemann et al. (1998) measure the overlap of masks and centerlines. These methods train on human labels, which exist for few regions.

### 2.2 Map Data as Weak Supervision

Map data can replace manual labels at the cost of label noise. Mnih and Hinton (2012) trained road detectors for aerial images on map data with losses that tolerate omitted and misregistered labels. Mnih (2013) released the Massachusetts roads dataset, whose labels derive from map data. Kaiser et al. (2017) trained segmentation networks for buildings and roads on labels from online maps and reported that large volumes of such labels can replace a large part of the manual labels. Bonafilia et al. (2019) scaled OSM supervision to about 1.8 million tiles and filtered out sparsely mapped tiles. Their training tiles and their model remained private. The contributions of data scale, label noise, label date, and the tile filter to the reported advantage are therefore unknown.

### 2.3 Pretrained Encoders, Topology Losses, and Self-Training

Pretrained encoders now serve many dense prediction tasks. ConvNeXt modernized the convolutional encoder (Liu et al., 2022). DINOv2 learns general visual features by self-supervision (Oquab et al., 2024), and DINOv3 releases such models for natural and aerial images (Siméoni et al., 2025). SatlasPretrain pretrains encoders on a large remote sensing dataset with many label types (Bastani et al., 2023), and the Dense Prediction Transformer (DPT) decodes the features of vision transformers (Ranftl et al., 2021). For thin structures, clDice compares the soft skeletons of prediction and target to preserve connectivity (Shit et al., 2021). Self-training lets a teacher label unlabeled images for a student, which improved ImageNet classification (Xie et al., 2020). Promptable segmentation started with the first SAM (Kirillov et al., 2023), and SAM 3 segments every instance of a concept given as a noun phrase (Carion et al., 2025). Their effect under OSM supervision remains untested.

### 2.4 Lane-Level Maps from Aerial Imagery

Lane-level maps add lane lines, crossings, stop lines, and arrows to the road graph. SkyScapes provides dense labels of lane markings and other urban classes in aerial images (Azimi et al., 2019). Liu et al. (2024) compared twelve segmentation models fine-tuned for lane marking extraction from aerial imagery. Büchner et al. (2023) predicted and aggregated lane graphs for urban automated driving. Simulators consume such networks. SUMO imports road networks from OSM with its converter netconvert (Lopez et al., 2018). The driving simulator Car Learning to Act (CARLA) of Dosovitskiy et al. (2017) loads road networks in the OpenDRIVE format (Association for Standardization of Automation and Measuring Systems, n.d.; CARLA Team, n.d.). Marking labels usually require manual annotation. National open data such as the Dutch Basisregistratie Grootschalige Topografie (BGT) and the road markings of Rijkswaterstaat could replace part of this annotation. To our knowledge, no study has tested whether layered predictions trained on such labels yield better lane geometry than the OSM to SUMO path.

## 3 Method

We trained and evaluated every model with the `orx` command line tool of the repository. Track A uses satellite imagery with OSM training labels and human test labels. Track B uses Dutch aerial imagery with automatic labels from national open data. Section 3.6 lists the preregistration commits.

### 3.1 Data

Track A uses the six road areas of interest (AOIs) of SpaceNet. SpaceNet 3 provides Vegas, Paris, Shanghai, and Khartoum, and SpaceNet 5 provides Moscow and Mumbai (Van Etten et al., 2018; SpaceNet, n.d.). Each chip covers 1300 × 1300 px of WorldView-3 imagery at 0.3 m with human road centerlines. We warped every chip to the Universal Transverse Mercator zone of its AOI at 0.6 m and stretched each band linearly from its 2nd to its 98th percentile to 8 bit. OSM road ways came from two attic snapshots per AOI, one at the imagery date and one at 2026-12-05. As in Bonafilia et al. (2019), every OSM way became a 3 m line (5 px at 0.6 m). A chip entered OSM-supervised training only when the zoom 15 tile of its centroid held at least 25 OSM ways. Validation and test chips skip this filter and carry the human centerlines, rasterized as 3 m lines.

The block split groups chips by zoom 15 tile and assigns whole tiles to train, validation, and test at 70%, 10%, and 20% per AOI. Of its 3,597 training chips, 2,795 pass the tile filter and hold at least 25% valid imagery. E-A1 instead uses four leave-one-city-out (LOCO) configurations. Each holds out one SpaceNet 3 city and trains on the other five AOIs. The DeepGlobe arm trains on the human masks of the 6,226 labeled DeepGlobe tiles (Demir et al., 2018), resampled from 0.5 m to 0.6 m. The challenge never released its validation and test masks, so we split the labeled tiles into train, validation, and test at 80%, 10%, and 10%. The 49 Massachusetts test images (Mnih, 2013) were resampled from 1.0 m to 0.6 m.

The OSM labels differ from the human labels. Against current OSM, the omission of human road length ranges from 13.4% in Vegas to 74.0% in Shanghai at a tolerance of 3 m. The commission of OSM length ranges from 20.1% in Vegas to 66.3% in Moscow. Date-matched OSM has a higher omission than current OSM in all six AOIs. `docs/data_card.md` gives the full noise analysis.

Track B uses three Dutch regions of 30 × 30 blocks. A block measures 153.6 m (1,920 px at 8 cm). Rotterdam (urban) and Hattemerbroek (rural, with a motorway) provide the training and validation blocks, and Zoetermeer (suburban) provides the test blocks. Validation takes 10% of the groups of 3 × 3 blocks of each training region. The imagery is the 2026 orthophoto of Beeldmateriaal Nederland at 8 cm. We kept a block when at least 1% of its pixels are carriageway. The labels hold five layers: L0 drivable surface, L1 lane lines, L2 crossings, L3 stop and give-way lines, and L4 arrows. L0 comes from the carriageway polygons of the BGT. L1, L3, and L4 come from the road markings of the Geografische Areaalregistratie of Rijkswaterstaat (GDR), restricted to the visible paint inside each marking corridor. L2 comes from the GDR crossing areas. GDR covers the roads of Rijkswaterstaat only. The marking layers are therefore unknown on municipal paved ground, and the real labels supervise markings almost only on motorways and their ramps.

Synthetic scenes of 512 px at 8 cm render the same five layers with exact labels. The generator draws road surfaces with textures, lane lines, special markings, wear, occluders, and a sensor model. Marking dimensions follow the Dutch guideline CROW publication 207 (CROW, 2024) and the GDR types. Scenes are composited onto 1,980 road-free windows of training blocks. Five sets of 10,000 scenes share their seeds: the full generator and four variants that each switch off textures, occluders, wear, or the sensor model. Figure 2 shows scenes of the full generator.

Two test sets serve Track B. T2 holds the automatic labels of the 800 Zoetermeer test blocks. The gold test set T1 holds 60 tiles of 512 px from the Zoetermeer test blocks and 20 tiles of SWISSIMAGE 10 cm around Winterthur, resampled to 8 cm. Of the 60 Dutch tiles, 20 are centered on OSM nodes of marked crossings, 20 on OSM nodes of traffic signals, stop signs, or give-way signs, and 20 on random points with at least 10% drivable surface. The Swiss tiles follow the same rules in the proportions 7, 7, and 6.

### 3.2 Models

B0 reimplements the DLinkNet-34 of Bonafilia et al. (2019). It combines an ImageNet ResNet-34 encoder (He et al., 2016), a center block of cascaded dilated 3 × 3 convolutions with rates 1, 2, 4, and 8 whose outputs are summed, and a LinkNet decoder (Chaurasia & Culurciello, 2017; Zhou et al., 2018). As in the original, GroupNorm (Wu & He, 2018) replaces every BatchNorm, here with 32 groups.

E-A2 compared four encoder candidates for M1 with one seed each: ConvNeXt-T (Liu et al., 2022), SatlasPretrain Swin-V2-B with aerial weights (Bastani et al., 2023), DINOv2 ViT-B (Oquab et al., 2024), and DINOv3 ViT-L/16 pretrained on satellite imagery (Siméoni et al., 2025). ConvNeXt-T and SatlasPretrain feed a U-Net decoder, and DINOv2 and DINOv3 feed a DPT head. The ablation then adds one component to B0 at a time. The remote sensing (RS) candidate with the higher validation APLS replaces the network of B0 in B0+RS (H2a). M2 adds the clDice loss (Shit et al., 2021) to the binary cross-entropy (BCE) and Dice losses of B0 (H2b). M3 replaces the fixed 3 m lines with class-aware widths from the OSM tags and an ignore band around each line, and M4 trains on the OSM snapshot at the imagery date (both H2c). M5 runs one round of self-training. A teacher run with the same seed predicts every training chip. Its confident components farther than 3 m from OSM roads, with skeletons of at least 30 m, join the OSM target as roads. Pixels of intermediate confidence are ignored, and a student trains from scratch with the M6 augmentation (H2d). M6 applies a current training recipe with AdamW (Loshchilov & Hutter, 2019), a cosine schedule, an exponential moving average of the weights, stronger augmentation, and test-time augmentation (H2e). M7 converts each prediction into a graph and prunes spurs, closes gaps, and simplifies lines, with three thresholds tuned on validation. The full model F combines every component among M1 to M4 and M6 that raises the seed 0 validation APLS of B0. None did, so F equals B0. B0+M5 became the final model, because its mean validation APLS over three seeds exceeds that of B0.

Track B trains a U-Net (Ronneberger et al., 2015) with an ImageNet ResNet-34 encoder. The layered head predicts one sigmoid channel per layer and learns from BCE and Dice per layer, with clDice on the lane lines. Unknown pixels enter no loss. The flat head predicts one softmax over background and the five layers. Its target takes the first positive layer in the order arrow, stop line, lane line, crossing, and surface. A flat pixel carries no label when its class depends on an unknown layer, so the flat head learns the carriageway from about 18% of the pixels that the layered head learns from. A post-hoc control trains the flat head with the marginal loss for partial labels of Shi et al. (2021), which learns from the same labels as the layered head.

Four data regimes train these heads. R trains on real blocks only, and S on synthetic scenes only. Synthetic pretraining and real fine-tuning (SR) trains for 10,000 steps on synthetic scenes and then for 10,000 steps on real blocks. M trains on mixed batches of four real crops and four synthetic scenes. E-B4 trains R layered at a model ground sample distance (GSD) of 15 cm and 30 cm and scores both arms on the 8 cm labels.

E-B5 runs SAM 3 (Carion et al., 2025) without training. Each layer receives one noun-phrase prompt: "road", "lane line", "crosswalk", "stop line", and "arrow marking". A layer prediction is the union of the instances with a score above 0.5. A sixth prompt, "road marking", is scored against the union of the marking layers.

E-B6 measures lane counts and lane widths at stations every 5 m along the OSM ways inside the T1 tiles, away from junctions. A lane model measures each station on the cross-section of its way. The drivable surface gives the carriageway, the lane lines give the lane boundaries, and the gaps between the boundaries give the lanes. The reference applies the lane model to the drivable surface and the annotated lane lines of T1. The layer pipeline applies it to the predicted layers of R layered, and the gold layer pipeline to the label rasters of T1. The OSM pipeline reads the lanes of the SUMO edges that netconvert (Lopez et al., 2018) builds from the OSM ways with its default options. The export converts the layer pipeline on one group of 3 × 3 Dutch test blocks into a SUMO network and an OpenDRIVE file. Each OSM segment of the group takes the median lane count and lane width of its stations, and netconvert builds both files from these segments.

### 3.3 Training

Each Track A model trained for 20,000 steps of batch 8 on random crops of 512 px. The loss was BCE plus soft Dice, and Adam ran at a learning rate of 2 × 10⁻⁴, reduced by a factor of 0.2 on plateau. Augmentation used flips, transposition, small affine transforms, and color jitter, and training used bf16 mixed precision. We validated every 1,000 steps, selected the checkpoint on the validation split, and evaluated it once on the test split. Inference used a single pass at a threshold of 0.5. E-A1, E-A3, E-A5, and E-A7 ran three seeds per configuration, E-A2 and E-A4 ran one seed, and E-A8 ran B0 and B0+M5 with six new seeds. E-A5 fine-tuned each seed of B0+M5 for another 2,000 steps at 0.1 times its learning rate. E-A7 trained B0 on the human labels of 2,783 of its training chips.

Track B runs followed the same schedule on crops of 512 px. Half of the real crops were centered on marking pixels, so that rare layers enter training. Validation selected the checkpoint by the mean IoU of the five layers on the real validation blocks. Every Track B arm ran three seeds, except the four E-B3 variants with one seed each. All runs trained on one NVIDIA GeForce RTX 5080 with 16 GB. The experiments used 87.4 of the agreed 250 GPU-hours: 7.8 for E-A1, 54.71 for the rest of Track A, and 24.83 for Track B (Appendix D).

### 3.4 Measurements

Track A scores each test chip with the pixel IoU against the human centerlines rasterized as 3 m lines. Relaxed completeness, correctness, and quality (Wiedemann et al., 1998) and the relaxed F1 compare the predicted and the human centerlines with a tolerance of 2 m. The clDice score compares skeletons (Shit et al., 2021). APLS compares shortest paths in the predicted and the human road graphs (Van Etten et al., 2018). We computed it with the CosmiQ implementation at a pinned commit. Pooled metrics count the pixels of all test chips together.

E-A6 deletes 20% of the current OSM ways of each AOI and road class in the test region with three seeds. The M7 graph of each run is then conflated against the remaining OSM. Candidates are the graph parts farther than 5 m from every remaining way, in connected pieces of at least 10 m. Deleted roads are the human centerline parts within 5 m of a deleted way and farther than 5 m from every remaining way. Absent roads are the human centerline parts farther than 5 m from every way of the snapshot. Recall is the share of deleted or absent road length within 5 m of a candidate. Precision is the share of candidate length within 5 m of a human centerline.

Track B scores each tile with the pixel IoU of each layer. The tile mIoU averages the layers that the label or the prediction holds. A spurious marking layer holds predicted positives and no labeled positives on a tile, and it enters the tile mIoU as an IoU of 0. Line F1 at 1 px and at 3 px compares the predicted and the labeled lane lines with these tolerances. E-B6 scores lane count accuracy and lane width error at each station.

### 3.5 Annotation

T1 requires manual labels. The first annotator labels all 80 tiles in Label Studio, and a second annotator labels 16 of them. Both follow `docs/annotation_guide.md` and the protocol in the preregistration. The Dutch tiles start from pre-annotations of the automatic labels, and no model output enters the labels. Agreement per layer is the pixel IoU and Cohen's κ over the pixels that both annotators label.

### 3.6 Analysis

We averaged each chip or tile metric over the seeds of a configuration. Paired comparisons used the Wilcoxon signed-rank test (Wilcoxon, 1945) across chips or tiles, with Holm correction (Holm, 1979) within each preregistered family. The matched-pairs rank-biserial correlation r (Kerby, 2014) serves as effect size. The 95% CIs of mean differences are BCa bootstrap intervals (Efron, 1987) with 10,000 resamples of spatial groups. The groups are zoom 15 tiles in Track A, groups of 3 × 3 blocks in T2, and single tiles in T1. H2d and H3a are non-inferiority tests with a margin of 0.02 in correctness and in tile mIoU. H3c requires a drop of at least 0.10 in line F1 at 3 px. Exploratory tests report unadjusted p-values.

A post-hoc re-analysis repeated each test and exploratory comparison of E-A1, E-A3, E-A5, E-A7, E-B1 to E-B4, and the post-hoc control with the training runs as the unit. The chip-level tests average each chip over the runs, so their CIs omit the variation between runs. In the re-analysis, the value of a run is its mean over the chips of the chip-level test. Welch's t-test (Welch, 1947) compares the run values of two arms and gives the 95% CI, and a paired t-test compares two post-processing variants of the same runs. The Holm families, margins, and decision rules stay as preregistered. With three runs per arm, these tests have 2 to 4 degrees of freedom. An exploratory analysis repeated the Track A tests at thresholds that each run tuned on its validation tiles (Appendix A.14).

The preregistration (`docs/preregistration.md`) fixed the hypotheses, arms, metrics, and tests before the first run of each experiment. The commits are a47027c for E-A1, c21f674 for E-A2 to E-A5, 82d10fd for E-A6, 0d7753f for E-B1 to E-B4, 19ef2c0 for the T1 protocol, 0a06c2b for E-B6, and 08bed3d for E-B5. The post-hoc control of H3a was registered in 402feed after the E-B1 results and before its first run. The run-level re-analysis and E-A7 were registered in 59fc50a after the other results and before either ran. E-A8 was registered in 1726441 before its first run. Appendix C lists the deviations that affect the results, and `docs/progress.md` records every decision and deviation per phase.

## 4 Results

In the following, we report the results per experiment. Appendices A and B hold the remaining tables.

### 4.1 Reproduction of the OSM Advantage (E-A1)

H1 was not supported (Table 2). The OSM arm reached a higher tile IoU than the DeepGlobe arm on Vegas, with a mean difference of 0.043 (95% CI [0.040, 0.046], r = 0.85). The DeepGlobe arm reached a higher tile IoU on Paris by 0.060 (r = -0.65), on Shanghai by 0.091 (r = -0.67), on Khartoum by 0.072 (r = -0.65), and on Massachusetts by 0.166 (r = -1.00). The Holm-adjusted p was below .001 on all five targets. On Massachusetts, the DeepGlobe arm reached the higher tile IoU on 48 of the 49 tiles.

Table 1. Pooled test IoU of the OSM and the DeepGlobe arms and the values of Bonafilia et al. (2019). Our values are the mean ± SD over the runs of an arm.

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

Table 2. Paired tests of H1 on tile IoU. The mean difference is OSM minus DeepGlobe, with a BCa bootstrap CI over blocks.

<!-- table: e_a1: paired tests -->
| Comparison | Target | Pairs | Blocks | Mean difference [95% CI] | Median difference | W | p (Holm) | r | Supported |
|---|---|---|---|---|---|---|---|---|---|
| OSM vs DeepGlobe | Vegas | 939 | 219 | 0.043 [0.040, 0.046] | 0.048 | 33106 | < .001 | 0.85 | yes |
| OSM vs DeepGlobe | Paris | 235 | 78 | -0.060 [-0.078, -0.044] | -0.032 | 4044 | < .001 | -0.65 | no |
| OSM vs DeepGlobe | Shanghai | 997 | 233 | -0.091 [-0.105, -0.078] | -0.071 | 79633 | < .001 | -0.67 | no |
| OSM vs DeepGlobe | Khartoum | 248 | 78 | -0.072 [-0.093, -0.052] | -0.073 | 5207 | < .001 | -0.65 | no |
| OSM vs DeepGlobe | Massachusetts | 49 | 49 | -0.166 [-0.194, -0.144] | -0.144 | 1 | < .001 | -1.00 | no |
<!-- /table -->

In pooled IoU, our OSM arm stayed below the paper on all six targets, and our DeepGlobe arm exceeded the paper on all five targets with a paper value (Table 1). The OSM arm stayed below the paper by 0.058 (Paris) to 0.176 (Vegas) on the SpaceNet cities, by 0.105 on Massachusetts, and by 0.375 on the DeepGlobe test split. The DeepGlobe arm exceeded the paper by 0.034 (Vegas) to 0.139 (Paris) on the SpaceNet cities and by 0.100 on Massachusetts. The ordering of the two arms matched Bonafilia et al. (2019) on Vegas only. On its own test split, the DeepGlobe arm reached 0.601, and the OSM arm reached 0.190.

The skeleton metrics favored the DeepGlobe arm on all five test targets in the exploratory analysis (Appendix A.1). The OSM advantage on Vegas appeared only in the pixel metrics. There, the OSM arm had the higher pixel precision (0.308 against 0.233), and the DeepGlobe arm had the higher pixel recall (0.640 against 0.567).

### 4.2 Encoders and Ablation (E-A2, E-A3)

Self-training was the only component that supported its hypothesis at the chip level (Tables 4 and 5). B0+M5 raised completeness by 0.036 [0.031, 0.041], and its correctness rose by 0.044 [0.035, 0.053], which passes the non-inferiority check of H2d. B0+M5 also reached a higher test APLS than B0 with every seed, 0.330 to 0.339 against 0.296 to 0.308. Across training runs, the completeness gain was not significant (Section 4.11).

However, H2a, H2b, H2c, and H2e were not supported. The Satlas encoder (B0+RS) lowered APLS by 0.034 [-0.043, -0.026], and we found no statistically significant difference in IoU between B0+RS and B0 (Holm p = .801, r = 0.01). The clDice loss (B0+M2) lowered APLS by 0.018 [-0.025, -0.011]. The noise-aware targets (B0+M3) and the date-matched labels (B0+M4) lowered IoU by 0.044 and 0.051 and relaxed F1 by 0.016 and 0.076. The training recipe (B0+M6) raised IoU by 0.005, relaxed F1 by 0.012, and clDice by 0.019. We found no statistically significant difference in APLS between B0+M6 and B0 (Holm p = .116, r = -0.08), so H2e failed on one of its four metrics.

Table 3. Validation APLS of the M1 candidates with seed 0 (E-A2).

<!-- table: e_a2: selection -->
| Selection | Candidate | Runs | Validation value | Baseline | Baseline value | Chosen | Above baseline |
|---|---|---|---|---|---|---|---|
| M1 | B0+ConvNeXt-T | 1 | 0.311 | B0 | 0.314 | yes | no |
| M1 | B0+Satlas | 1 | 0.275 | B0 | 0.314 |  | no |
| M1 | B0+DINOv2 | 1 | 0.213 | B0 | 0.314 |  | no |
| M1 | B0+DINOv3 | 1 | 0.201 | B0 | 0.314 |  | no |
<!-- /table -->

Table 4. Outcome of each hypothesis of E-A3.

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

Table 5. Hypothesis tests of E-A3 on the test chips. Each mean difference is the arm minus B0.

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

No encoder of the pilot reached the validation APLS of the ResNet-34 in B0 (Table 3). ConvNeXt-T came closest at 0.311 and became M1. With seed 0, DINOv2 and DINOv3 lowered test APLS by 0.095 and 0.105. Over three seeds, B0+M1 lowered IoU by 0.010 and APLS by 0.035 in the exploratory tests. B0 with BatchNorm in place of GroupNorm lowered test IoU by 0.006 [-0.011, -0.002] and APLS by 0.009 [-0.016, -0.003] with seed 0.

Graph post-processing (M7) raised test APLS by 0.017 [0.015, 0.019] for B0 and by 0.012 [0.011, 0.014] for B0+M5 in the exploratory tests. Both chose a corner of the preregistered grid. A wider grid added 0.007 [0.004, 0.010] and 0.003 [0.001, 0.005], respectively (Appendix A.10). Figure 1 compares B0 and B0+M5 on eight test chips.

![Figure 1](../results/e_a3/figures/qualitative_grid.jpg)

Figure 1. Eight test chips spread over the APLS differences between B0+M5 and B0. Human labels are yellow, and predictions above 0.5 are blue on a grayscale copy of the image. SpaceNet imagery, CC BY-SA 4.0.

### 4.3 Label Quantity and Tile Filter (E-A4)

Fewer training labels lowered every test metric. With 10% and 30% of the training blocks, APLS fell by 0.085 and 0.053. The tile filter threshold of 25 ways in B0 gave the highest test APLS among the thresholds of 0, 10, 25, and 50 ways. However, B0 reached a test APLS between 0.296 and 0.308 over its three seeds, a range of 0.012. The APLS differences of the other thresholds lay between 0.009 and 0.021, so one seed per arm does not separate them from the variation between seeds. The APLS differences of the block subsets are more than four times this range (Appendix A.4).

### 4.4 Fine-Tuning and Training with Human Labels (E-A5, E-A7)

Fine-tuning on few human labels raised every test metric of B0+M5 (Table 6). With the human labels of 1% of the training chips (48 chips), IoU rose by 0.073 [0.065, 0.081] and APLS by 0.053 [0.040, 0.067]. With 5% and 10%, IoU rose by 0.085 and 0.092, and APLS rose by 0.056 and 0.060. All six Holm-adjusted p were below .001, with r between 0.45 and 0.93. The 1% subset gave 79% of the IoU gain and 88% of the APLS gain of the 10% subset.

Table 6. Tests of the fine-tuned models against B0+M5 on the test chips.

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

Fine-tuning narrowed the predicted roads on the test chips from 12.1 px to between 6.9 and 7.1 px. Per AOI, APLS rose most in Shanghai, from 0.171 to at least 0.328, and in Moscow, from 0.233 to at least 0.311. It fell in Vegas and Khartoum with every fraction.

Training on the human labels of the B0 training chips gave the highest test metrics of Track A (E-A7, Table A20). This human-label arm exceeded B0 by 0.165 [0.152, 0.180] in IoU and by 0.200 [0.180, 0.221] in APLS. It exceeded B0+M5 by 0.154 [0.142, 0.167] and 0.168 [0.150, 0.187], and it exceeded 10% human labels by 0.063 [0.057, 0.069] and 0.108 [0.098, 0.119]. All six Holm-adjusted p were below .001, with r between 0.88 and 0.99 (Table A22). The six differences also held with the training runs as the unit (Table E4).

B0+M5 closed 9% of the IoU difference between B0 and the human-label arm and 16% of the APLS difference. Fine-tuning on 10% of the human labels closed 64% and 46%. We computed these shares from the mean chip metrics without a test. Per AOI, the human-label arm exceeded the APLS of B0 most in Shanghai, with 0.465 against 0.134, and least in Vegas, with 0.763 against 0.736 (Table A23). The human-label arm predicted roads 6.4 px wide on the test chips, against 9.9 px for B0.

### 4.5 Road Graphs and Missing-Road Recovery (E-A6)

With M7, each of the six test runs of B0 and B0+M5 yielded 18,369 to 21,560 edges and 1,096 to 1,165 km of road. On the test chips, B0 reached a mean APLS of 0.302 ± 0.006 over three seeds and 0.319 ± 0.005 with M7. B0+M5 reached 0.334 ± 0.005 and 0.346 ± 0.003 with M7.

Both models recovered most deleted roads and few absent roads (Table 7). B0 recovered 0.718 [0.676, 0.757] of the deleted road length, and B0+M5 recovered 0.742 [0.704, 0.777]. For absent roads, the recall fell to 0.185 [0.165, 0.206] and 0.210 [0.190, 0.232]. Absent roads made up 585.4 km, or 33.9% of the 1,728.7 km of human centerlines in the test region. Deleted roads made up 201.2 km. Precision was 0.772 [0.744, 0.793] for B0 and 0.778 [0.749, 0.799] for B0+M5. Hence 22% to 23% of the candidate length lay farther than 5 m from every human centerline.

Table 7. Precision and recall of the candidates of both models. Each ratio pools nine runs, three training seeds times three deletion seeds.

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

B0+M5 recovered more roads than B0 at a similar precision. Its recall of deleted roads was higher by 0.023 [0.017, 0.032], and its recall of absent roads by 0.025 [0.021, 0.031]. Its precision differed by 0.006 [-0.001, 0.013]. These comparisons are exploratory. The review load was 49.8 candidate pieces and 2.86 km of candidate road per km² of imagery for B0, and 48.5 pieces and 3.02 km for B0+M5.

Recall depended on the city and the road class. The recall of deleted roads was highest in Vegas (0.944 for B0 and 0.942 for B0+M5) and lowest in Mumbai (0.434 and 0.468). Motorways reached the highest recall (0.860 and 0.880). Service roads form the largest class with 1,515 deleted ways per seed and reached 0.601 and 0.624. Nobody reviewed the candidates. The share of the unmatched candidate length that shows real roads without a human label is therefore unknown.

### 4.6 Layered Heads, Data Regimes, and Resolution (E-B1, E-B2, E-B4)

H3a and H3b were supported at the chip level, and H3c was not supported (Tables 8 and 9). The layered head raised tile mIoU over the flat head by 0.271 [0.251, 0.290] in R and by 0.281 [0.264, 0.298] in SR. Both lower bounds exceed the non-inferiority bound of -0.02. Surface IoU rose by 0.275 [0.253, 0.297] in R and by 0.247 [0.227, 0.268] in SR. The marking layers showed no consistent difference. In R, line IoU changed by 0.001 [-0.001, 0.005], and arrow IoU changed by -0.005 [-0.011, -0.001].

Table 8. Outcome of each hypothesis of E-B1, E-B2, and E-B4.

<!-- table: e_b: hypotheses -->
| Hypothesis | Comparisons | Comparisons holding | Status | Contradicted |
|---|---|---|---|---|
| H3a | 2 | 2 | supported |  |
| H3b | 1 | 1 | supported |  |
| H3c | 1 | 0 | not supported |  |
<!-- /table -->

Table 9. Hypothesis tests on the test blocks of T2.

<!-- table: e_b: tests -->
| Hypothesis | Comparison | Metric | Check | Pairs | Dropped | Mean difference [95% CI] | Median difference | W | p (Holm) | r | Result |
|---|---|---|---|---|---|---|---|---|---|---|---|
| H3a | R layered vs R flat | mIoU | noninferiority (0.02) | 800 | 0 | 0.271 [0.251, 0.290] | 0.267 | 2242 |  | 0.99 | non-inferior |
| H3a | SR layered vs SR flat | mIoU | noninferiority (0.02) | 800 | 0 | 0.281 [0.264, 0.298] | 0.275 | 1162 |  | 0.99 | non-inferior |
| H3b | SR layered vs R layered | mIoU | superiority | 800 | 0 | 0.020 [0.011, 0.031] | 0.003 | 139571 | .002 | 0.13 | favors SR layered |
| H3c | R layered vs R layered 30 cm | Line F1 (3 px) | superiority | 84 | 716 | 0.030 [0.015, 0.056] | 0.004 | 99 | < .001 | 0.84 | favors R layered |
| H3c | R layered vs R layered 30 cm | Line F1 (3 px) | margin (0.1) | 84 | 716 | 0.030 [0.015, 0.056] | 0.004 | 99 |  | 0.84 | not shown |
<!-- /table -->

The post-hoc control separated two causes of the H3a effect: the output structure of the heads and their use of partial labels (Table 10). The partial-label loss raised the tile mIoU of the flat head by 0.179 [0.164, 0.194] in R and by 0.204 [0.187, 0.221] in SR, which is 66% and 73% of the H3a effect. The surface IoU of the flat partial head differed from that of the layered head by 0.003 [-0.003, 0.009] in R and by 0.003 [-0.005, 0.009] in SR, inside the H3a margin of 0.02. The layered head still exceeded the flat partial head in tile mIoU by 0.091 [0.082, 0.100] in R (p < .001, r = 0.82) and by 0.077 [0.067, 0.086] in SR (p < .001, r = 0.73).

Spurious marking layers carried this gap. The flat partial head predicted at least one spurious marking layer in 521.0 test blocks per run in R and in 414.7 in SR, against 230.7 and 159.0 for the layered head. The tile mIoU over the layers with labeled positives leaves out spurious layers. On this metric, added after the control results, we found no statistically significant difference between the layered head and the flat partial head in R (0.002 [-0.004, 0.007], p = .157, r = 0.06) or in SR (0.000 [-0.007, 0.007], p = .941, r = 0.00). Both CIs lie inside the H3a margin of 0.02. With the training runs as the unit, the CIs spanned 0.12 in R and 0.29 in SR (Section 4.11).

Table 10. Exploratory tests of the post-hoc control with unadjusted p-values.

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

SR layered raised tile mIoU over R layered by 0.020 [0.011, 0.031] (Holm p = .002, r = 0.13), and no layer metric rose. Surface IoU changed by -0.005 [-0.010, 0.000], and line F1 at 3 px changed by -0.010 [-0.018, -0.004]. The gain in tile mIoU came from fewer spurious markings. Labeled markings occur in 51 of the 800 test blocks. SR layered predicted at least one spurious marking layer in 159.0 test blocks per run, and R layered in 230.7. On the tile mIoU over the layers with labeled positives, SR layered differed from R layered by -0.006 [-0.012, -0.002] (unadjusted p = .006, r = -0.11). The tile mIoU of single seeds ranged from 0.329 to 0.458 for SR layered and from 0.332 to 0.401 for R layered. The width of each range exceeds both differences. With the training runs as the unit, we found no statistically significant difference in tile mIoU between SR layered and R layered (Holm p = 1.000, Section 4.11).

At a GSD of 30 cm, line F1 at 3 px fell by 0.030 [0.015, 0.056] (Holm p < .001, r = 0.84). The lower bound lies below the preregistered drop of 0.10, so H3c was not supported. The test paired 84 tiles, because the other 716 tiles have no line F1 in any run of one arm. The pooled line F1 at 3 px fell from 0.953 to 0.926, and the pooled line IoU fell from 0.820 to 0.454. At 1 px, line F1 fell by 0.048 [0.029, 0.077] in the exploratory test. The 15 cm arm reached the highest pooled line F1 at 3 px (0.964 ± 0.010).

Synthetic scenes alone did not transfer to the Dutch imagery. S layered reached a tile mIoU of 0.071 and a pooled line IoU of 0.233 ± 0.042, and it predicted spurious markings in 791.0 of the 800 test blocks. Mixed batches (M) changed tile mIoU by -0.093 [-0.111, -0.073] against R layered, and SR layered exceeded M layered by 0.113 [0.096, 0.129].

### 4.7 Synthetic Realism (E-B3)

Every E-B3 model stayed below a tile mIoU of 0.08 on the real test blocks. The four variants reached tile mIoUs between 0.048 and 0.076, and S layered reached 0.079 with seed 0. The three seeds of S layered ranged from 0.058 to 0.079. The variant without the sensor model fell below this range, 0.031 [0.025, 0.040] below seed 0 of S layered. The variants without textures, occluders, and wear lay within the range.

![Figure 2](../results/data_nl/figures/synth_gallery.jpg)

Figure 2. Synthetic scenes of the full generator with their five layers. Backgrounds are windows of the 8 cm orthophoto (Beeldmateriaal Nederland, CC BY 4.0).

### 4.8 SAM 3 Zero-Shot Baseline (E-B5)

SAM 3 segmented every layer with labeled pixels worse than R layered (Table 11). At the score threshold 0.5, R layered exceeded SAM 3 in surface IoU by 0.019 [0.008, 0.031], in line IoU by 0.233 [0.158, 0.306], in stop IoU by 0.242 [0.128, 0.430], in arrow IoU by 0.276 [0.177, 0.366], and in line F1 at 3 px by 0.064 [0.033, 0.107]. The prompt "stop line" found no labeled stop or give-way line, so the stop IoU of SAM 3 is 0. Crossing IoU is 0 for every arm on T2. The pooled mIoU of SAM 3 was 0.219, and that of R layered was 0.379.

However, the mean tile mIoU favored SAM 3 by 0.026 [0.011, 0.041] (r = 0.17). The difference came from the blocks without markings. On a block whose label holds no marking, the tile mIoU of a model without spurious markings equals its surface IoU, and each spurious marking layer adds an IoU of 0. SAM 3 predicted spurious markings on 119 test blocks, and R layered on 230.7. The secondary score threshold of 0.3 lowered the mean tile mIoU of SAM 3 to 0.320 and raised the blocks with spurious markings to 347. The prompt "road marking" reached a pooled IoU of 0.354 against the union of the marking layers at 0.5 and of 0.268 at 0.3.

Table 11. Exploratory tests of SAM 3 against R layered on the test blocks of T2, score threshold 0.5.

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

### 4.9 Lane-Level Geometry and Simulation Export (E-B6)

The H3d tests wait for the annotation of T1 (Table 12). The export of the Dutch block group `zoetermeer/5/3` converted without error. Seed 0 of R layered predicted its 9 blocks, and the lane model measured the stations of its OSM segments. netconvert wrote the SUMO network and the OpenDRIVE file. `netconvert --opendrive-files` read the OpenDRIVE file without error, and every exported edge kept its lane count.

Table 12. Tests of H3d on the Dutch tiles of T1.

<!-- table: e_b6: lane tests -->
<!-- /table -->

Additionally, the OpenDRIVE file loaded in version 1.0 of the driving simulator CARLA (Dosovitskiy et al., 2017; Table 13). We added this check after the preregistration, so it enters no hypothesis test. The CARLA client library read all 213 roads with their lane counts, and the largest lane width difference was 0.000 m. In standalone mode, a CARLA server generated the world from the file in 17.2 s, and again all 213 roads kept their lane count. A car started 0.5 m above a driving lane of the longest road. After 100 ticks of 0.05 s, its height above the lane was -0.032 m, so the car rested on the generated road.

Table 13. Check of the OpenDRIVE export in CARLA 1.0.

<!-- table: e_b6: carla -->
| Check | CARLA | Roads | Roads with their lane count | Largest width difference (m) | Vehicle height above lane (m) | Status |
|---|---|---|---|---|---|---|
| Client library, no server | 1.0 | 213 | 213 | 0.000 |  | passed |
| Standalone mode | 1.0 | 213 | 213 | 0.000 | -0.03 | passed |
<!-- /table -->

### 4.10 Gold Test Set T1

T1 repeats every comparison of T2 and of E-B5 as an exploratory test, with every tile as its own bootstrap group. The models predict each tile in one pass of 512 px. The annotation of T1 was pending on 2026-12-12, so its tables in Appendix B are empty.

### 4.11 Run-Level Re-Analysis

Two of the three supported hypotheses lost their support when the training runs were the unit (Tables 14 and 15). Self-training raised completeness by 0.036 [0.015, 0.056] (t(3.0) = 5.62, unadjusted p = .011), and its correctness passed the non-inferiority check with 0.044 [0.019, 0.069]. After Holm correction over the 12 tests of E-A3, p was .089, so H2d did not hold. The H3b difference of 0.020 in tile mIoU had a CI of [-0.115, 0.156] (t(3.0) = 0.47, unadjusted p = .668, Holm p = 1.000), because the SDs of the runs were 0.066 for SR layered and 0.034 for R layered. H3a held: the layered head exceeded the flat head by 0.271 [0.186, 0.355] in R and by 0.281 [0.125, 0.436] in SR.

The other confirmatory outcomes kept their status. The OSM arm of E-A1 exceeded the DeepGlobe arm on Vegas by 0.043 [0.017, 0.070] (Holm p = .020), and the DeepGlobe arm exceeded the OSM arm on the other four targets (Holm p between .004 and .020). The Satlas encoder lowered APLS by 0.034 [-0.047, -0.021] (Holm p = .043). The noise-aware and the date-matched labels lowered IoU by 0.043 and 0.051 (Holm p = .004 and .031). We found no statistically significant difference at the run level in the APLS of B0+M2 (-0.018 [-0.053, 0.017], Holm p = .906), so the contradiction of H2b rests on the chip level only. All six tests of E-A5 held (Holm p ≤ .009). M7 raised APLS by 0.017 [0.014, 0.020] for B0 and by 0.012 [0.008, 0.016] for B0+M5 in paired tests over runs (p = .002 and .006).

In the post-hoc control, the partial-label loss raised the tile mIoU of the flat head by 0.179 [0.052, 0.306] in R and by 0.204 [0.064, 0.344] in SR (p = .026 and .023). We found no statistically significant difference between the layered head and the flat partial head in tile mIoU (R: 0.091 [-0.014, 0.196], p = .071; SR: 0.077 [-0.066, 0.219], p = .209) or in tile mIoU over labeled layers (R: 0.002 [-0.058, 0.062]; SR: 0.000 [-0.146, 0.146]). Appendix E gives every run-level test.

Table 14. Outcome of each hypothesis of E-A3 with the training runs as the unit, next to its chip-level status.

<!-- table: e_a3: seed-level hypotheses -->
| Hypothesis | Comparisons | Comparisons holding | Status | Chip-level status | Contradicted |
|---|---|---|---|---|---|
| H2a | 1 | 0 | not supported | not supported | B0+RS vs B0: apls |
| H2b | 1 | 0 | not supported | not supported |  |
| H2c (M3) | 1 | 0 | not supported | not supported | B0+M3 vs B0: iou |
| H2c (M4) | 1 | 0 | not supported | not supported | B0+M4 vs B0: iou |
| H2d | 1 | 0 | not supported | supported |  |
| H2e | 1 | 0 | not supported | not supported |  |
<!-- /table -->

Table 15. Outcome of each hypothesis of E-B1, E-B2, and E-B4 with the training runs as the unit, next to its chip-level status.

<!-- table: e_b: seed-level hypotheses -->
| Hypothesis | Comparisons | Comparisons holding | Status | Chip-level status | Contradicted |
|---|---|---|---|---|---|
| H3a | 2 | 2 | supported | supported |  |
| H3b | 1 | 0 | not supported | supported |  |
| H3c | 1 | 0 | not supported | not supported |  |
<!-- /table -->

### 4.12 Replication of Self-Training (E-A8)

H2d held in six new runs per arm (Table A25). B0+M5 exceeded B0 in tile completeness by 0.039 [0.026, 0.052] (t(9.7) = 6.61, p < .001, d = 3.82). Correctness rose by 0.040 [0.015, 0.066] and passed the non-inferiority check. At the chip level, the gain was 0.039 [0.034, 0.043] (r = 0.79, p < .001; Table A26). Pooled over nine runs per arm, the gain was 0.038 [0.029, 0.047] (exploratory, Table A27).

The size of this gain depends on the probability threshold. At thresholds tuned on validation data, we found no statistically significant difference in completeness (0.009 [-0.000, 0.018], t(6.9) = 2.35, p = .052, d = 1.35), and correctness rose by 0.065 [0.039, 0.091] (exploratory, Appendix A.14).

## 5 Discussion

### 5.1 Why Did the OSM Arm Fall Short of the Original Results?

Data scale seems the most likely reason. Each of our OSM configurations trained on 350 to 438 km² of valid imagery. The OSM model of Bonafilia et al. (2019) trained on about 1.8 million tiles of 2048 px, which is about 1,150 times the pixel count of the 6,226 DeepGlobe training tiles. Our DeepGlobe arm trained on 1,305 km², three to four times as much imagery as each OSM configuration. Our OSM configurations may hold too few map labels for the effect that Kaiser et al. (2017) reported. On the same training chips, human labels raised IoU by 0.165 and APLS by 0.200 (E-A7).

A second explanation is the width of roads and labels. Both arms predicted wider roads than the test labels, which measure 5.1 to 5.6 px. The OSM arm predicted 8.8 to 13.9 px after training on 5 px lines, and the DeepGlobe arm 13.4 to 18.5 px. OSM labels caused most of the extra width of B0: with human labels, its median predicted width fell from 7.6 to 5.1 px (exploratory, Appendix A.15). The OSM advantage on Vegas appeared only in the pixel metrics, where the narrower OSM predictions gained precision. Bonafilia et al. (2019) followed Singh et al. (2018), who dilated the centerlines to about 12 m. With 12 m labels, the DeepGlobe arm led on all four SpaceNet cities by 0.094 to 0.229 in tile IoU (exploratory, Appendix A.9). Label width thus does not explain the original order. A test of RQ1 at the original scale needs the original training set or an open set of comparable size.

### 5.2 Which Post-2019 Components Help under OSM Supervision?

Under OSM supervision, the two interventions that added labels improved the model. Self-training added confident predictions to the OSM target and raised completeness and APLS (H2d), also in six new runs per arm (E-A8). At tuned thresholds, its gain lay mostly in correctness (Appendix A.14). Fine-tuning added human labels of 1% to 10% of the training chips and raised APLS by 0.053 to 0.060 at both levels of analysis. With 10% of the human labels, fine-tuning closed 64% of the IoU difference and 46% of the APLS difference between B0 and the model trained on all human labels (E-A7). Changes to the OSM labels themselves did not help. Noise-aware widths and date-matched labels lowered IoU and relaxed F1 (H2c). Date-matched OSM has a higher omission than current OSM in all six AOIs, so it removes roads that the human labels contain.

Newer pretrained encoders did not improve on the ImageNet ResNet-34. No encoder of the pilot reached the validation APLS of B0, and the Satlas encoder lowered APLS (H2a). A potential explanation is that label noise limits what a stronger encoder can learn. Another explanation is our budget of 20,000 steps of batch 8, which may be too short for ViT encoders with DPT heads. The clDice loss also lowered APLS at the chip level (H2b). Shit et al. (2021) designed this loss to preserve connectivity. One potential explanation is that clDice enforces the connectivity of the OSM label skeletons, which also contain the omissions and offsets of OSM. The most important implication for practitioners is therefore to improve the labels: one round of self-training and a small set of human labels from the target region.

### 5.3 Do Deletion Experiments Measure What OSM Lacks?

Deletion experiments overstate the recall of roads that OSM lacks. The recall of deleted roads exceeded the recall of absent roads by a factor of 3.9 for B0 and 3.5 for B0+M5. The label noise analysis placed 20.4% of the human road length on the training chips farther than 10 m from current OSM, and 50.8% in Shanghai. A model trained on OSM learns which roads OSM maps, and deleted OSM roads resemble these roads. The low recall of absent roads is consistent with this view. Absent roads within 10 m of a way, which can include offset OSM roads, had a recall of 0.313 for B0, against 0.115 beyond 10 m (Appendix A.11). Evaluations of missing-road detection should therefore report the recall of roads absent from OSM, measured against human labels, next to the recall of deleted roads.

### 5.4 What Does the Layered Head Contribute?

The layered head gained mostly from its use of partial labels. The flat target assigns one class per pixel. A carriageway pixel with unknown markings therefore carries no flat label, and the flat head learned the carriageway from about 18% of the pixels available to the layered head. With the marginal loss of Shi et al. (2021), the surface IoU of the flat head came within 0.003 of the layered head. The remaining gap came from spurious markings, and the tile mIoU over labeled layers showed no statistically significant difference. Once both heads used partial labels, their chip-level difference on the labeled layers of T2 stayed inside the margin of 0.02. The run-level CIs of this difference spanned 0.12 in R and 0.29 in SR, so three runs per arm cannot show the two heads equivalent.

Further, tile mIoU on T2 rewards models that predict few markings, because labeled markings occur in 51 of the 800 test blocks. This property explains why SAM 3 led R layered in tile mIoU while it segmented every labeled layer worse. It also explains why synthetic pretraining raised the tile mIoU (H3b) while it lowered the tile mIoU over labeled layers by 0.006. Neither difference was significant at the run level. We therefore recommend reporting the IoU of each layer and the tile mIoU over labeled layers next to the tile mIoU. Only T1, with markings on municipal roads, can show whether the spurious markings are false.

### 5.5 Can Synthetic Scenes Replace Real Labels?

Synthetic scenes alone transferred poorly to real imagery. S layered reached a tile mIoU of 0.071 and predicted spurious markings in 791.0 of the 800 test blocks. Without the sensor model, the tile mIoU fell by another 0.031, which indicates that image degradation matters most among the four generator components. The generator draws junctions as two straight roads, vehicles as flat shapes, and tree crowns as single blobs, and these simplifications could explain part of the gap. Synthetic scenes helped only as pretraining before real fine-tuning, and only through fewer spurious markings.

### 5.6 What Do Three Training Runs Support?

Three runs per arm support only effects that are large relative to the spread between runs. The chip-level tests ask whether the trained models differ on new chips of the same regions. The run-level tests ask whether the training procedures differ. At the chip level, B0+M6 raised IoU by 0.005 with a Holm-adjusted p below .001, while the IoU of the three B0 runs had an SD of 0.005 on the same chips. At the run level, H2d and H3b lost their support with three runs per arm, and E-A8 restored it for H2d at threshold 0.5. The effects that held were large relative to the SDs of the runs: H3a, H2d in E-A8, fine-tuning, training on human labels, M7, and the IoU losses of the noise-aware and date-matched labels. We therefore recommend reporting both levels and choosing the number of runs for the smallest effect of interest.

## 6 Limitations

Our training data are small compared with those of Bonafilia et al. (2019). E-A1 therefore tests the OSM advantage at the scale of SpaceNet. Additionally, the DeepGlobe test split comes from the labeled DeepGlobe training tiles, because the challenge never released its test masks.

The test labels of T2 are automatic and partial. Labeled lane lines occur in 51 test blocks, arrows in 21, stop lines in 7, and crossings in 1, where the crossing label covers 24 px. The validation split holds crossings and stop lines in 1 block each, so checkpoint selection depended on single validation blocks. Over the last eight validations of R layered seed 0, the validation mIoU ranged from 0.381 to 0.606 and the crossing IoU from 0.033 to 0.957. T1 was not annotated as of 2026-12-12. H3d and every test on gold labels therefore remain open.

Further, several results rest on few seeds. E-A2, E-A4, and E-B3 ran one seed per arm, and the selection of F used seed 0 alone. With three runs per arm, H3b lost its support at the run level. Runs with the same seed are not bit-identical: a stopped DeepGlobe run and its repeat reached a validation IoU of 0.474 and 0.457 after 1,000 steps. Only E-A8 had an a priori power analysis. The numbers of chips and tiles followed from the datasets, and the other numbers of seeds followed from the compute budget.

Finally, nobody reviewed the E-A6 candidates, so their unmatched length mixes false positives and real roads without human labels. The CARLA check covered loading the export, the lane counts and widths, and a car resting on the road. Driving behavior on the exported network remains untested.

## 7 Conclusion

We reimplemented the OSM-supervised road extraction of Bonafilia et al. (2019), ran 123 training runs, and preregistered ten hypotheses. The OSM-trained model exceeded the DeepGlobe-trained model on one of five targets, so H1 was not supported at our data scale. Self-training (H2d), the layered head (H3a), and synthetic pretraining (H3b) were supported at the chip level. H3a held across training runs, and H2d held in a preregistered replication. At tuned thresholds, self-training mainly raised correctness. The other five training components and the resolution effect (H3c) were not supported. Human labels of the same chips raised IoU by 0.165, and fine-tuning on 10% of them closed 64% of this difference. The recall of deleted OSM roads was 3.5 to 3.9 times the recall of roads absent from OSM. The layered head gained mostly from partial labels. The next steps are annotating T1, which tests H3d, and more training runs for H3b.

## Open Science

The code, the configurations, the preregistration, the per-run results, the analysis scripts, and this report are available at https://github.com/M-Colley/open-road-extraction under the Apache-2.0 license. `orx report --matrix <name>` regenerates every table from `results/`, and `orx ablate --matrix <name>` reruns an experiment from the cached data. Section 3.6 lists the preregistration commits. `docs/data_card.md` and `docs/model_card.md` give the license of every dataset and every set of weights. SpaceNet labels and the label rasters derived from them are CC BY-SA 4.0. OSM data and databases derived from them are ODbL. The Dutch aerial imagery is CC BY 4.0, and BGT and GDR are CC0 1.0. DeepGlobe and Massachusetts data are limited to research use and are not redistributed. No weights trained on DeepGlobe are released.

## Acknowledgments

Map data © OpenStreetMap contributors, available under the Open Database License. Aerial imagery of the Netherlands: Beeldmateriaal Nederland, CC BY 4.0. SWISSIMAGE: © swisstopo. SpaceNet imagery and labels are available under CC BY-SA 4.0. E-B5 uses the SAM Materials of Meta under the SAM License, and section 1.b.ii of that license asks for this acknowledgement.

## References

- Association for Standardization of Automation and Measuring Systems. (n.d.). ASAM OpenDRIVE. https://www.asam.net/standards/detail/opendrive/
- Azimi, S. M., Henry, C., Sommer, L., Schumann, A., & Vig, E. (2019). SkyScapes: Fine-grained semantic understanding of aerial scenes. In Proceedings of the IEEE/CVF International Conference on Computer Vision (pp. 7392–7402). https://doi.org/10.1109/ICCV.2019.00749
- Barrington-Leigh, C., & Millard-Ball, A. (2017). The world's user-generated road map is more than 80% complete. PLOS ONE, 12(8), e0180698. https://doi.org/10.1371/journal.pone.0180698
- Bastani, F., He, S., Abbar, S., Alizadeh, M., Balakrishnan, H., Chawla, S., Madden, S., & DeWitt, D. (2018). RoadTracer: Automatic extraction of road networks from aerial images. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (pp. 4720–4728). https://doi.org/10.1109/CVPR.2018.00496
- Bastani, F., Wolters, P., Gupta, R., Ferdinando, J., & Kembhavi, A. (2023). SatlasPretrain: A large-scale dataset for remote sensing image understanding. In Proceedings of the IEEE/CVF International Conference on Computer Vision (pp. 16726–16736). https://doi.org/10.1109/ICCV51070.2023.01538
- Batra, A., Singh, S., Pang, G., Basu, S., Jawahar, C. V., & Paluri, M. (2019). Improved road connectivity by joint learning of orientation and segmentation. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (pp. 10377–10385). https://doi.org/10.1109/CVPR.2019.01063
- Bertels, J., Robben, D., Vandermeulen, D., & Suetens, P. (2021). Theoretical analysis and experimental validation of volume bias of soft Dice optimized segmentation maps in the context of inherent uncertainty. Medical Image Analysis, 67, 101833. https://doi.org/10.1016/j.media.2020.101833
- Bonafilia, D., Yang, D., Gill, J., & Basu, S. (2019). Building high resolution maps for humanitarian aid and development with weakly- and semi-supervised learning. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition Workshops. https://openaccess.thecvf.com/content_CVPRW_2019/papers/cv4gc/Bonafilia_Building_High_Resolution_Maps_for_Humanitarian_Aid_and_Development_with_CVPRW_2019_paper.pdf
- Büchner, M., Zürn, J., Todoran, I.-G., Valada, A., & Burgard, W. (2023). Learning and aggregating lane graphs for urban automated driving. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (pp. 13415–13424). https://doi.org/10.1109/CVPR52729.2023.01289
- Carion, N., Gustafson, L., Hu, Y.-T., Debnath, S., Hu, R., Suris, D., et al. (2025). SAM 3: Segment anything with concepts. arXiv:2511.16719. https://arxiv.org/abs/2511.16719
- CARLA Team. (n.d.). ASAM OpenDRIVE standalone mode [Web page]. CARLA documentation. https://carla.readthedocs.io/en/latest/adv_opendrive/
- Chaurasia, A., & Culurciello, E. (2017). LinkNet: Exploiting encoder representations for efficient semantic segmentation. In IEEE Visual Communications and Image Processing (pp. 1–4). https://doi.org/10.1109/VCIP.2017.8305148
- CROW. (2024). CROW publication 207.
- Demir, I., Koperski, K., Lindenbaum, D., Pang, G., Huang, J., Basu, S., et al. (2018). DeepGlobe 2018: A challenge to parse the Earth through satellite images. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition Workshops. https://doi.org/10.1109/CVPRW.2018.00031
- Dosovitskiy, A., Ros, G., Codevilla, F., Lopez, A., & Koltun, V. (2017). CARLA: An open urban driving simulator. In Proceedings of the 1st Annual Conference on Robot Learning, PMLR 78 (pp. 1–16). https://proceedings.mlr.press/v78/dosovitskiy17a.html
- Efron, B. (1987). Better bootstrap confidence intervals. Journal of the American Statistical Association, 82(397), 171–185. https://doi.org/10.1080/01621459.1987.10478410
- Haklay, M., & Weber, P. (2008). OpenStreetMap: User-generated street maps. IEEE Pervasive Computing, 7(4), 12–18. https://doi.org/10.1109/MPRV.2008.80
- He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. In Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (pp. 770–778). https://doi.org/10.1109/CVPR.2016.90
- He, S., Bastani, F., Jagwani, S., Alizadeh, M., Balakrishnan, H., Chawla, S., et al. (2020). Sat2Graph: Road graph extraction through graph-tensor encoding. In Computer Vision, ECCV 2020 (pp. 51–67). Springer. https://doi.org/10.1007/978-3-030-58586-0_4
- Hetang, C., Xue, H., Le, C., Yue, T., Wang, W., & He, Y. (2024). Segment anything model for road network graph extraction. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition Workshops (pp. 2556–2566). https://doi.org/10.1109/CVPRW63382.2024.00262
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. Scandinavian Journal of Statistics, 6(2), 65–70. https://www.jstor.org/stable/4615733
- Kaiser, P., Wegner, J. D., Lucchi, A., Jaggi, M., Hofmann, T., & Schindler, K. (2017). Learning aerial image segmentation from online maps. IEEE Transactions on Geoscience and Remote Sensing, 55(11), 6054–6068. https://doi.org/10.1109/TGRS.2017.2719738
- Kerby, D. S. (2014). The simple difference formula: An approach to teaching nonparametric correlation. Comprehensive Psychology, 3, 11.IT.3.1. https://doi.org/10.2466/11.IT.3.1
- Kirillov, A., Mintun, E., Ravi, N., Mao, H., Rolland, C., Gustafson, L., et al. (2023). Segment anything. In Proceedings of the IEEE/CVF International Conference on Computer Vision (pp. 3992–4003). https://doi.org/10.1109/ICCV51070.2023.00371
- Lipton, Z. C., Elkan, C., & Naryanaswamy, B. (2014). Optimal thresholding of classifiers to maximize F1 measure. In Machine Learning and Knowledge Discovery in Databases (pp. 225–239). Springer. https://doi.org/10.1007/978-3-662-44851-9_15
- Liu, W., Qiao, S., Gao, K., He, H., Chapman, M. A., Xu, L., & Li, J. (2024). Advancements in road lane mapping: Comparative fine-tuning analysis of deep learning-based semantic segmentation methods using aerial imagery. arXiv:2410.05717. https://arxiv.org/abs/2410.05717
- Liu, Z., Mao, H., Wu, C.-Y., Feichtenhofer, C., Darrell, T., & Xie, S. (2022). A ConvNet for the 2020s. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (pp. 11966–11976). https://doi.org/10.1109/CVPR52688.2022.01167
- Lopez, P. A., Behrisch, M., Bieker-Walz, L., Erdmann, J., Flötteröd, Y.-P., Hilbrich, R., et al. (2018). Microscopic traffic simulation using SUMO. In 21st International Conference on Intelligent Transportation Systems (pp. 2575–2582). https://doi.org/10.1109/ITSC.2018.8569938
- Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization. In International Conference on Learning Representations. https://arxiv.org/abs/1711.05101
- Mnih, V. (2013). Machine learning for aerial image labeling [Doctoral dissertation, University of Toronto]. https://www.cs.toronto.edu/~vmnih/docs/Mnih_Volodymyr_PhD_Thesis.pdf
- Mnih, V., & Hinton, G. E. (2012). Learning to label aerial images from noisy data. In Proceedings of the 29th International Conference on Machine Learning. https://icml.cc/imls/conferences/2012/papers/318.pdf
- Oquab, M., Darcet, T., Moutakanni, T., Vo, H., Szafraniec, M., Khalidov, V., et al. (2024). DINOv2: Learning robust visual features without supervision. Transactions on Machine Learning Research. https://openreview.net/forum?id=a68SUt6zFt
- Ranftl, R., Bochkovskiy, A., & Koltun, V. (2021). Vision transformers for dense prediction. In Proceedings of the IEEE/CVF International Conference on Computer Vision (pp. 12159–12168). https://doi.org/10.1109/ICCV48922.2021.01196
- Ronneberger, O., Fischer, P., & Brox, T. (2015). U-Net: Convolutional networks for biomedical image segmentation. In Medical Image Computing and Computer-Assisted Intervention (pp. 234–241). Springer. https://doi.org/10.1007/978-3-319-24574-4_28
- Shi, G., Xiao, L., Chen, Y., & Zhou, S. K. (2021). Marginal loss and exclusion loss for partially supervised multi-organ segmentation. Medical Image Analysis, 70, 101979. https://doi.org/10.1016/j.media.2021.101979
- Shit, S., Paetzold, J. C., Sekuboyina, A., Ezhov, I., Unger, A., Zhylka, A., et al. (2021). clDice: A novel topology-preserving loss function for tubular structure segmentation. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (pp. 16555–16564). https://doi.org/10.1109/CVPR46437.2021.01629
- Siméoni, O., Vo, H. V., Seitzer, M., Baldassarre, F., Oquab, M., Jose, C., et al. (2025). DINOv3. arXiv:2508.10104. https://arxiv.org/abs/2508.10104
- Singh, S., Batra, A., Pang, G., Torresani, L., Basu, S., Paluri, M., & Jawahar, C. V. (2018). Self-supervised feature learning for semantic segmentation of overhead imagery. In British Machine Vision Conference. http://bmvc2018.org/contents/papers/0345.pdf
- SpaceNet. (n.d.). SpaceNet 5 challenge [Web page]. https://spacenet.ai/sn5-challenge/
- Van Etten, A., Lindenbaum, D., & Bacastow, T. M. (2018). SpaceNet: A remote sensing dataset and challenge series. arXiv:1807.01232. https://arxiv.org/abs/1807.01232
- Welch, B. L. (1947). The generalization of "Student's" problem when several different population variances are involved. Biometrika, 34(1–2), 28–35. https://doi.org/10.1093/biomet/34.1-2.28
- Wiedemann, C., Heipke, C., Mayer, H., & Jamet, O. (1998). Empirical evaluation of automatically extracted road axes. In K. J. Bowyer & P. J. Phillips (Eds.), Empirical Evaluation Methods in Computer Vision (pp. 172–187). IEEE Computer Society Press.
- Wilcoxon, F. (1945). Individual comparisons by ranking methods. Biometrics Bulletin, 1(6), 80–83. https://doi.org/10.2307/3001968
- Wu, Y., & He, K. (2018). Group normalization. In Computer Vision, ECCV 2018 (pp. 3–19). Springer. https://doi.org/10.1007/978-3-030-01261-8_1
- Xie, Q., Luong, M.-T., Hovy, E., & Le, Q. V. (2020). Self-training with Noisy Student improves ImageNet classification. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (pp. 10684–10695). https://doi.org/10.1109/CVPR42600.2020.01070
- Zhou, L., Zhang, C., & Wu, M. (2018). D-LinkNet: LinkNet with pretrained encoder and dilated convolution for high resolution satellite imagery road extraction. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition Workshops. https://doi.org/10.1109/CVPRW.2018.00034
- zlckanata. (2018). DeepGlobe-Road-Extraction-Challenge [Computer software]. GitHub. https://github.com/zlckanata/DeepGlobe-Road-Extraction-Challenge

## Appendix A: Track A

### A.1 E-A1 Secondary Metrics

Pixel precision, pixel recall, and the two widths entered the report after the results were known, so they are exploratory. A width is the number of road pixels per skeleton pixel at 0.6 m. The DeepGlobe arm has the higher completeness, quality, and clDice on all five test targets. On Vegas, it also has the higher correctness (0.650 against 0.612).

Table A1. Secondary metrics of the OSM and the DeepGlobe arms per test target.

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

### A.2 E-A2: Encoder Pilot and BatchNorm Check

Table A2. Test chip metrics of the E-A2 arms.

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

Table A3. Mean differences of the E-A2 arms from B0 on the test chips, with BCa bootstrap CIs over blocks.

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

Table A4. Pooled test metrics of the E-A2 arms.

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

Table A5. Test chip metrics of the E-A2 arms per AOI.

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

### A.3 E-A3: Ablation

Table A6. Selection of the final model by the mean validation APLS over three seeds.

<!-- table: e_a3: selection -->
| Selection | Candidate | Runs | Validation value | Baseline | Baseline value | Chosen | Above baseline |
|---|---|---|---|---|---|---|---|
| final | B0+M5 | 3 | 0.351 | B0 | 0.317 | yes | yes |
<!-- /table -->

Table A7. Test chip metrics of the E-A3 arms.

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

Table A8. Exploratory tests of E-A3 with unadjusted p-values.

<!-- table: e_a3: exploratory tests -->
| Hypothesis | Comparison | Metric | Check | Pairs | Dropped | Mean difference [95% CI] | Median difference | W | p | r | Result |
|---|---|---|---|---|---|---|---|---|---|---|---|
|  | B0+M1 vs B0 | IoU | superiority | 889 | 78 | -0.010 [-0.013, -0.007] | -0.009 | 116778 | < .001 | -0.36 | favors B0 |
|  | B0+M1 vs B0 | APLS | superiority | 881 | 86 | -0.035 [-0.042, -0.030] | -0.020 | 73823 | < .001 | -0.58 | favors B0 |
|  | B0 (m7) vs B0 | APLS | superiority | 881 | 86 | 0.017 [0.015, 0.019] | 0.012 | 36802 | < .001 | 0.78 | favors B0 (m7) |
|  | B0+M5 (m7) vs B0+M5 | APLS | superiority | 881 | 86 | 0.012 [0.011, 0.014] | 0.008 | 56203 | < .001 | 0.67 | favors B0+M5 (m7) |
<!-- /table -->

Table A9. Pooled test metrics of the E-A3 arms.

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

Table A10. Test chip metrics of the E-A3 arms per AOI.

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

![Figure A1](../results/e_a3/figures/failure_cases.jpg)

Figure A1. The eight test chips with the lowest APLS of B0+M5, with ties broken by the longer human road length. Human labels are yellow, and predictions above 0.5 are blue on a grayscale copy of the image. SpaceNet imagery, CC BY-SA 4.0.

### A.4 E-A4: Label Quantity and Tile Filter

Table A11. Test chip metrics of the E-A4 arms.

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

Table A12. Mean differences of the E-A4 arms from B0 on the test chips.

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

Table A13. Pooled test metrics of the E-A4 arms.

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

### A.5 E-A5: Fine-Tuning with Human Labels

Table A14. Test chip metrics of the fine-tuned models.

<!-- table: e_a5: chip metrics -->
| Arm | Runs | IoU | Relaxed F1 | clDice | APLS |
|---|---|---|---|---|---|
| B0+M5 | 3 | 0.249 [0.232, 0.267] | 0.472 [0.439, 0.506] | 0.472 [0.442, 0.503] | 0.334 [0.300, 0.372] |
| 1% human labels | 3 | 0.320 [0.303, 0.339] | 0.589 [0.561, 0.618] | 0.534 [0.508, 0.561] | 0.387 [0.359, 0.418] |
| 5% human labels | 3 | 0.332 [0.313, 0.351] | 0.602 [0.573, 0.631] | 0.549 [0.522, 0.576] | 0.390 [0.360, 0.423] |
| 10% human labels | 3 | 0.339 [0.321, 0.358] | 0.613 [0.585, 0.642] | 0.560 [0.533, 0.587] | 0.393 [0.364, 0.427] |
<!-- /table -->

Table A15. Pooled test metrics of the fine-tuned models.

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

Table A16. Test chip metrics of the fine-tuned models per AOI.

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

### A.6 E-A6: Missing-Road Recovery

Table A17. Missing roads in the test region per AOI.

<!-- table: e_a6: missing roads -->
| AOI | Test chips | Valid km² | Centerline km | Ways in the test region | Deleted ways | Deleted road km | Absent road km | Absent road km beyond 10 m |
|---|---|---|---|---|---|---|---|---|
| Khartoum | 50 | 5.7 | 133.8 | 787 | 157 | 16.8 | 38.0 | 20.9 |
| Moscow | 272 | 30.3 | 423.4 | 5,136 | 1,028 | 45.5 | 172.4 | 92.4 |
| Mumbai | 197 | 29.7 | 251.3 | 3,407 | 680 | 27.1 | 77.0 | 25.3 |
| Paris | 48 | 4.5 | 44.4 | 728 | 145 | 5.1 | 12.7 | 7.3 |
| Shanghai | 213 | 27.1 | 444.0 | 1,256 | 252 | 34.0 | 264.8 | 222.2 |
| Vegas | 187 | 22.7 | 431.9 | 4,508 | 901 | 72.8 | 20.5 | 8.9 |
| Total | 967 | 120.1 | 1,728.7 | 15,822 | 3,163 | 201.2 | 585.4 | 377.1 |
<!-- /table -->

Table A18. Recall of deleted roads per road class.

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

Table A19. Precision and recall of deleted roads per AOI.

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

### A.7 E-A7: Human-Label Reference

Table A20. Mean chip metrics of the E-A7 arms on the test chips with block bootstrap 95% CIs.

<!-- table: e_a7: chip metrics -->
| Arm | Runs | IoU | Relaxed F1 | clDice | APLS |
|---|---|---|---|---|---|
| B0 | 3 | 0.233 [0.215, 0.254] | 0.426 [0.392, 0.463] | 0.412 [0.381, 0.446] | 0.302 [0.267, 0.342] |
| B0+M5 | 3 | 0.249 [0.232, 0.267] | 0.472 [0.439, 0.506] | 0.472 [0.442, 0.503] | 0.334 [0.300, 0.372] |
| 10% human labels | 3 | 0.339 [0.321, 0.358] | 0.613 [0.585, 0.642] | 0.560 [0.533, 0.587] | 0.393 [0.364, 0.427] |
| Human labels | 3 | 0.399 [0.381, 0.416] | 0.687 [0.662, 0.711] | 0.632 [0.607, 0.656] | 0.501 [0.475, 0.530] |
<!-- /table -->

Table A21. Pooled metrics of the E-A7 arms (mean ± SD over runs).

<!-- table: e_a7: pooled metrics -->
| Arm | Target | Runs | IoU | Completeness | Correctness | Relaxed F1 | Quality | clDice | Mean APLS | Width (px) |
|---|---|---|---|---|---|---|---|---|---|---|
| B0 | val | 3 | 0.282 ± 0.005 | 0.440 ± 0.012 | 0.652 ± 0.008 | 0.525 ± 0.009 | 0.354 ± 0.008 | 0.527 ± 0.010 | 0.317 ± 0.011 | 10.296 ± 0.586 |
| B0 | test | 3 | 0.279 ± 0.003 | 0.442 ± 0.006 | 0.670 ± 0.009 | 0.532 ± 0.003 | 0.361 ± 0.003 | 0.527 ± 0.005 | 0.302 ± 0.006 | 9.869 ± 0.584 |
| B0+M5 | val | 3 | 0.286 ± 0.006 | 0.472 ± 0.004 | 0.677 ± 0.007 | 0.556 ± 0.005 | 0.383 ± 0.005 | 0.581 ± 0.002 | 0.351 ± 0.004 | 12.760 ± 0.752 |
| B0+M5 | test | 3 | 0.284 ± 0.005 | 0.473 ± 0.005 | 0.696 ± 0.009 | 0.563 ± 0.006 | 0.390 ± 0.006 | 0.579 ± 0.006 | 0.334 ± 0.005 | 12.065 ± 0.695 |
| 10% human labels | val | 3 | 0.373 ± 0.003 | 0.621 ± 0.007 | 0.763 ± 0.008 | 0.685 ± 0.005 | 0.517 ± 0.006 | 0.634 ± 0.004 | 0.404 ± 0.009 | 7.183 ± 0.105 |
| 10% human labels | test | 3 | 0.370 ± 0.004 | 0.623 ± 0.009 | 0.759 ± 0.010 | 0.685 ± 0.005 | 0.517 ± 0.006 | 0.630 ± 0.004 | 0.393 ± 0.006 | 6.955 ± 0.098 |
| Human labels | val | 3 | 0.432 ± 0.002 | 0.736 ± 0.003 | 0.780 ± 0.003 | 0.757 ± 0.002 | 0.608 ± 0.003 | 0.698 ± 0.002 | 0.506 ± 0.004 | 6.486 ± 0.198 |
| Human labels | test | 3 | 0.427 ± 0.001 | 0.730 ± 0.002 | 0.770 ± 0.002 | 0.750 ± 0.001 | 0.598 ± 0.001 | 0.692 ± 0.003 | 0.501 ± 0.002 | 6.433 ± 0.192 |
<!-- /table -->

Table A22. Exploratory tests of the human-label arm against B0, B0+M5, and 10% human labels on the test chips, with Holm correction over the six tests.

<!-- table: e_a7: tests -->
| Hypothesis | Comparison | Metric | Check | Pairs | Dropped | Mean difference [95% CI] | Median difference | W | p (Holm) | r | Result |
|---|---|---|---|---|---|---|---|---|---|---|---|
|  | Human labels vs B0 | IoU | superiority | 893 | 74 | 0.165 [0.152, 0.180] | 0.149 | 2199 | < .001 | 0.99 | favors Human labels |
|  | Human labels vs B0 | APLS | superiority | 881 | 86 | 0.200 [0.180, 0.221] | 0.175 | 12545 | < .001 | 0.93 | favors Human labels |
|  | Human labels vs B0+M5 | IoU | superiority | 892 | 75 | 0.154 [0.142, 0.167] | 0.141 | 3130 | < .001 | 0.98 | favors Human labels |
|  | Human labels vs B0+M5 | APLS | superiority | 881 | 86 | 0.168 [0.150, 0.187] | 0.139 | 21952 | < .001 | 0.88 | favors Human labels |
|  | Human labels vs 10% human labels | IoU | superiority | 891 | 76 | 0.063 [0.057, 0.069] | 0.053 | 15890 | < .001 | 0.91 | favors Human labels |
|  | Human labels vs 10% human labels | APLS | superiority | 881 | 86 | 0.108 [0.098, 0.119] | 0.085 | 21564 | < .001 | 0.88 | favors Human labels |
<!-- /table -->

Table A23. Test chip metrics of the E-A7 arms per AOI.

<!-- table: e_a7: per AOI -->
| Arm | AOI | Chips | IoU | Relaxed F1 | APLS |
|---|---|---|---|---|---|
| B0 | Khartoum | 50 | 0.332 | 0.620 | 0.406 |
| B0 | Moscow | 272 | 0.153 | 0.279 | 0.189 |
| B0 | Mumbai | 197 | 0.159 | 0.272 | 0.142 |
| B0 | Paris | 48 | 0.206 | 0.384 | 0.268 |
| B0 | Shanghai | 213 | 0.169 | 0.327 | 0.134 |
| B0 | Vegas | 187 | 0.460 | 0.821 | 0.736 |
| B0+M5 | Khartoum | 50 | 0.327 | 0.639 | 0.441 |
| B0+M5 | Moscow | 272 | 0.177 | 0.334 | 0.233 |
| B0+M5 | Mumbai | 197 | 0.193 | 0.324 | 0.186 |
| B0+M5 | Paris | 48 | 0.209 | 0.421 | 0.279 |
| B0+M5 | Shanghai | 213 | 0.191 | 0.388 | 0.171 |
| B0+M5 | Vegas | 187 | 0.443 | 0.830 | 0.741 |
| 10% human labels | Khartoum | 50 | 0.376 | 0.683 | 0.379 |
| 10% human labels | Moscow | 272 | 0.296 | 0.553 | 0.326 |
| 10% human labels | Mumbai | 197 | 0.218 | 0.421 | 0.207 |
| 10% human labels | Paris | 48 | 0.265 | 0.491 | 0.269 |
| 10% human labels | Shanghai | 213 | 0.335 | 0.618 | 0.330 |
| 10% human labels | Vegas | 187 | 0.500 | 0.841 | 0.721 |
| Human labels | Khartoum | 50 | 0.421 | 0.736 | 0.477 |
| Human labels | Moscow | 272 | 0.381 | 0.663 | 0.451 |
| Human labels | Mumbai | 197 | 0.272 | 0.515 | 0.326 |
| Human labels | Paris | 48 | 0.337 | 0.581 | 0.401 |
| Human labels | Shanghai | 213 | 0.406 | 0.697 | 0.465 |
| Human labels | Vegas | 187 | 0.517 | 0.853 | 0.763 |
<!-- /table -->

### A.8 E-A8: Replication of H2d

Table A24. Mean chip metrics of B0 and B0+M5 with seeds 3 to 8 on the test chips with block bootstrap 95% CIs.

<!-- table: e_a8: chip metrics -->
| Arm | Runs | IoU | Relaxed F1 | clDice | APLS |
|---|---|---|---|---|---|
| B0 | 6 | 0.233 [0.214, 0.253] | 0.428 [0.395, 0.464] | 0.410 [0.380, 0.444] | 0.286 [0.252, 0.324] |
| B0+M5 | 6 | 0.249 [0.232, 0.266] | 0.475 [0.444, 0.510] | 0.474 [0.444, 0.505] | 0.331 [0.298, 0.369] |
<!-- /table -->

Table A25. Run-level test of H2d with seeds 3 to 8, the confirmatory test of E-A8. The family holds one test, so p is unadjusted.

<!-- table: e_a8: seed-level tests -->
| Hypothesis | Comparison | Metric | Check | Runs | SD of runs | Mean difference [95% CI] | t | df | p | Family | Result | Chip-level result |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| H2d | B0+M5 vs B0 | Completeness | superiority | 6 vs 6 | 0.009 vs 0.011 | 0.039 [0.026, 0.052] | 6.61 | 9.7 | < .001 | Holm | favors B0+M5 | favors B0+M5 |
| H2d | B0+M5 vs B0 | Correctness | noninferiority (0.02) | 6 vs 6 | 0.010 vs 0.024 | 0.040 [0.015, 0.066] | 3.74 | 6.7 |  | Holm | non-inferior | non-inferior |
<!-- /table -->

Table A26. Chip-level test of H2d with seeds 3 to 8, a secondary analysis of E-A8. The family holds one test, so p is unadjusted.

<!-- table: e_a8: tests -->
| Hypothesis | Comparison | Metric | Check | Pairs | Dropped | Mean difference [95% CI] | Median difference | W | p (Holm) | r | Result |
|---|---|---|---|---|---|---|---|---|---|---|---|
| H2d | B0+M5 vs B0 | Completeness | superiority | 881 | 86 | 0.039 [0.034, 0.043] | 0.032 | 38000 | < .001 | 0.79 | favors B0+M5 |
| H2d | B0+M5 vs B0 | Correctness | noninferiority (0.02) | 868 | 99 | 0.039 [0.031, 0.046] | 0.026 | 68042 |  | 0.62 | non-inferior |
<!-- /table -->

Table A27. Exploratory run-level comparison of B0+M5 and B0 over seeds 0 to 8.

<!-- table: e_a8_pooled: seed-level tests -->
| Hypothesis | Comparison | Metric | Check | Runs | SD of runs | Mean difference [95% CI] | t | df | p | Family | Result | Chip-level result |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
|  | B0+M5 vs B0 | Completeness | superiority | 9 vs 9 | 0.008 vs 0.010 | 0.038 [0.029, 0.047] | 8.91 | 15.1 | < .001 | exploratory | favors B0+M5 | favors B0+M5 |
|  | B0+M5 vs B0 | Correctness | noninferiority (0.02) | 9 vs 9 | 0.012 vs 0.022 | 0.043 [0.025, 0.061] | 5.12 | 12.2 | < .001 | exploratory | non-inferior | non-inferior |
<!-- /table -->

### A.9 E-A1 on 12 m Test Labels

Singh et al. (2018) dilated the SpaceNet centerlines to 40 px at 0.3 m, which gives road masks of about 12 m. We evaluated the E-A1 runs again with the test centerlines rasterized as 12 m lines (`human_w12`). The test chips and the predictions were those of E-A1, so only the pixel metrics changed. We added this analysis after E-A1, so its tests are exploratory.

Table A28. Pooled test IoU of the OSM and the DeepGlobe arms on 12 m labels and the values of Bonafilia et al. (2019). Our values are the mean ± SD over the runs of an arm.

<!-- table: e_a1_w12: pooled IoU -->
| Target | OSM paper | OSM ours | OSM runs | DeepGlobe paper | DeepGlobe ours | DeepGlobe runs | Same order as paper |
|---|---|---|---|---|---|---|---|
| Vegas | 0.425 | 0.389 ± 0.036 | 3 | 0.172 | 0.484 ± 0.025 | 3 | no |
| Paris | 0.324 | 0.217 ± 0.014 | 3 | 0.161 | 0.411 ± 0.015 | 3 | no |
| Shanghai | 0.249 | 0.155 ± 0.019 | 3 | 0.171 | 0.301 ± 0.012 | 3 | no |
| Khartoum | 0.312 | 0.133 ± 0.024 | 3 | 0.184 | 0.385 ± 0.026 | 3 | no |
<!-- /table -->

Table A29. Exploratory paired tests on tile IoU with 12 m labels, with Holm correction over the four targets. The mean difference is OSM minus DeepGlobe, with a BCa bootstrap CI over blocks. Supported marks a Holm-adjusted p below .05 in the direction of H1.

<!-- table: e_a1_w12: paired tests -->
| Comparison | Target | Pairs | Blocks | Mean difference [95% CI] | Median difference | W | p (Holm) | r | Supported |
|---|---|---|---|---|---|---|---|---|---|
| OSM vs DeepGlobe | Vegas | 939 | 219 | -0.094 [-0.102, -0.085] | -0.102 | 33275 | < .001 | -0.85 | no |
| OSM vs DeepGlobe | Paris | 235 | 78 | -0.154 [-0.171, -0.137] | -0.174 | 224 | < .001 | -0.98 | no |
| OSM vs DeepGlobe | Shanghai | 997 | 233 | -0.146 [-0.154, -0.139] | -0.145 | 8616 | < .001 | -0.96 | no |
| OSM vs DeepGlobe | Khartoum | 248 | 78 | -0.229 [-0.254, -0.205] | -0.217 | 16 | < .001 | -1.00 | no |
<!-- /table -->

Table A30. Exploratory run-level tests on tile IoU with 12 m labels, with Holm correction over the four targets.

<!-- table: e_a1_w12: seed-level tests -->
| Comparison | Target | Runs | SD of runs | Mean difference [95% CI] | t | df | p (Holm) | Supported | Supported at chip level |
|---|---|---|---|---|---|---|---|---|---|
| OSM vs DeepGlobe | Vegas | 3 vs 3 | 0.036 vs 0.025 | -0.094 [-0.168, -0.021] | -3.72 | 3.6 | .025 | no | no |
| OSM vs DeepGlobe | Paris | 3 vs 3 | 0.010 vs 0.017 | -0.154 [-0.189, -0.119] | -13.52 | 3.2 | .002 | no | no |
| OSM vs DeepGlobe | Shanghai | 3 vs 3 | 0.019 vs 0.011 | -0.146 [-0.186, -0.107] | -11.39 | 3.2 | .002 | no | no |
| OSM vs DeepGlobe | Khartoum | 3 vs 3 | 0.022 vs 0.028 | -0.229 [-0.287, -0.171] | -11.21 | 3.8 | .002 | no | no |
<!-- /table -->

Table A31. Secondary pixel metrics and widths of the OSM and the DeepGlobe arms on 12 m labels.

<!-- table: e_a1_w12: secondary metrics -->
| Group | Target | Mean tile IoU | Pixel precision | Pixel recall | Predicted width (px) | Label width (px) |
|---|---|---|---|---|---|---|
| OSM | Vegas | 0.412 ± 0.036 | 0.860 ± 0.017 | 0.416 ± 0.042 | 13.903 ± 0.062 | 20.034 ± 0.000 |
| OSM | Paris | 0.151 ± 0.010 | 0.943 ± 0.013 | 0.220 ± 0.014 | 10.188 ± 0.243 | 21.465 ± 0.000 |
| OSM | Shanghai | 0.143 ± 0.019 | 0.779 ± 0.037 | 0.163 ± 0.023 | 10.127 ± 0.959 | 21.149 ± 0.000 |
| OSM | Khartoum | 0.127 ± 0.022 | 0.925 ± 0.020 | 0.135 ± 0.025 | 8.846 ± 0.411 | 19.788 ± 0.000 |
| DeepGlobe | Vegas | 0.506 ± 0.025 | 0.778 ± 0.008 | 0.561 ± 0.031 | 18.468 ± 0.716 | 20.034 ± 0.000 |
| DeepGlobe | Paris | 0.306 ± 0.017 | 0.882 ± 0.024 | 0.435 ± 0.022 | 13.441 ± 0.363 | 21.465 ± 0.000 |
| DeepGlobe | Shanghai | 0.289 ± 0.011 | 0.794 ± 0.003 | 0.327 ± 0.014 | 13.916 ± 0.599 | 21.149 ± 0.000 |
| DeepGlobe | Khartoum | 0.356 ± 0.028 | 0.843 ± 0.016 | 0.415 ± 0.033 | 13.681 ± 0.817 | 19.788 ± 0.000 |
<!-- /table -->

### A.10 M7 on a Wider Grid

Both configurations of E-A3 chose a corner of the preregistered M7 grid: s = 5 m, g = 25 m, and a = 45 degrees (Section 4.2). We therefore searched a wider grid on the same validation chips and seeds: s in {0, 2.5, 5} m, g in {25, 50, 100} m, and a in {45, 60, 90} degrees. The grid keeps the old corner, so its validation maximum is at least the preregistered one. We added this analysis after E-A3, so its tests are exploratory.

B0 chose s = 0 m, g = 50 m, and a = 90 degrees, and its mean validation APLS rose from 0.338 to 0.347. B0+M5 chose s = 0 m, g = 50 m, and a = 60 degrees, and its mean validation APLS rose from 0.363 to 0.365. A spur length of 0 m removes no spurs. Both gaps lie inside the grid. The angle of B0 lies at the edge of the grid again. From 60 to 90 degrees, its validation APLS rose by 0.001. On the test chips, the wider grid raised APLS by 0.007 [0.004, 0.010] for B0 (W = 107384, p < .001, r = 0.37) and by 0.003 [0.001, 0.005] for B0+M5 (W = 120455, p < .001, r = 0.26; Table A32). With the runs as the unit, the gain of B0 held at 0.007 [0.002, 0.012] (t(2.0) = 5.97, p = .027). We found no statistically significant difference in test APLS between the two grids for B0+M5 at the run level, with 0.003 [-0.001, 0.006] (t(2.0) = 3.59, p = .070; Table A33).

Table A32. Exploratory tests of M7 on the wider grid (m7w) against the preregistered grid (m7) on test APLS, with unadjusted p-values.

<!-- table: e_a3_m7w: exploratory tests -->
| Hypothesis | Comparison | Metric | Check | Pairs | Dropped | Mean difference [95% CI] | Median difference | W | p | r | Result |
|---|---|---|---|---|---|---|---|---|---|---|---|
|  | B0 (m7w) vs B0 (m7) | APLS | superiority | 881 | 86 | 0.007 [0.004, 0.010] | 0.004 | 107384 | < .001 | 0.37 | favors B0 (m7w) |
|  | B0+M5 (m7w) vs B0+M5 (m7) | APLS | superiority | 881 | 86 | 0.003 [0.001, 0.005] | 0.001 | 120455 | < .001 | 0.26 | favors B0+M5 (m7w) |
<!-- /table -->

Table A33. Exploratory run-level tests of M7 on the wider grid against the preregistered grid on test APLS.

<!-- table: e_a3_m7w: seed-level tests -->
| Hypothesis | Comparison | Metric | Check | Runs | SD of runs | Mean difference [95% CI] | t | df | p | Family | Result | Chip-level result |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
|  | B0 (m7w) vs B0 (m7) | APLS | superiority | 3 paired | 0.004 vs 0.005 | 0.007 [0.002, 0.012] | 5.97 | 2.0 | .027 | exploratory | favors B0 (m7w) | favors B0 (m7w) |
|  | B0+M5 (m7w) vs B0+M5 (m7) | APLS | superiority | 3 paired | 0.004 vs 0.003 | 0.003 [-0.001, 0.006] | 3.59 | 2.0 | .070 | exploratory | n.s. | favors B0+M5 (m7w) |
<!-- /table -->

### A.11 E-A6: Absent Roads by Distance

Absent roads mix roads that OSM lacks with OSM roads drawn more than 5 m from their human centerline (Section 5.3). We therefore split the absent roads at 10 m from every way of the snapshot, the threshold of the label noise analysis. We added this split after E-A6, so it is exploratory.

Of the 585.4 km of absent roads, 377.1 km lay farther than 10 m from every way (Table A17). Shanghai held 222.2 km of them. B0 recovered 0.313 [0.289, 0.341] of the absent roads within 10 m of a way and 0.115 [0.099, 0.131] of those beyond 10 m (Table A34). B0+M5 recovered 0.341 [0.315, 0.370] and 0.138 [0.122, 0.156]. B0+M5 exceeded B0 in both parts, by 0.028 [0.019, 0.037] within 10 m and by 0.024 [0.019, 0.030] beyond 10 m.

Table A34. Recall of the absent roads within and beyond 10 m of every OSM way of the snapshot, pooled over the runs and deletion seeds, with BCa bootstrap CIs over blocks.

<!-- table: e_a6: absent roads by distance -->
| Outcome | Model | Pooled | 95% CI | Runs, mean ± SD |
|---|---|---|---|---|
| Recall of absent roads 5 to 10 m from OSM | B0 | 0.313 | [0.289, 0.341] | 0.313 ± 0.013 |
| Recall of absent roads 5 to 10 m from OSM | B0+M5 | 0.341 | [0.315, 0.370] | 0.341 ± 0.004 |
| Recall of absent roads 5 to 10 m from OSM | B0+M5 minus B0 | +0.028 | [0.019, 0.037] | +0.028 ± 0.013 |
| Recall of absent roads beyond 10 m from OSM | B0 | 0.115 | [0.099, 0.131] | 0.115 ± 0.009 |
| Recall of absent roads beyond 10 m from OSM | B0+M5 | 0.138 | [0.122, 0.156] | 0.138 ± 0.008 |
| Recall of absent roads beyond 10 m from OSM | B0+M5 minus B0 | +0.024 | [0.019, 0.030] | +0.024 ± 0.014 |
<!-- /table -->

### A.12 E-A1: Width of the Predicted Roads

The OSM arm predicted roads 1.7 to 2.7 times as wide as the test labels after training on 5 px lines (Table A1). We added this analysis after the results, so it is exploratory. It reads the probability maps that the evaluation on 12 m labels cached. These maps depend only on the imagery and the model. At each threshold, the skeleton of the predicted mask gives one width per skeleton pixel: twice its distance to the nearest background pixel, minus one pixel. A skeleton pixel within 5 m of a SpaceNet centerline takes the lane count of the nearest centerline. The same estimator measures the 3 m test labels. A pixel is 0.6 m.

The estimator gave the 5 px test labels a median width of 4.7 px (Table A35). At threshold 0.5, the median width of the OSM arm grew from 8.3 px on one-lane roads to 10.7 px on roads with three or more lanes. For the DeepGlobe arm, which trained on road surfaces, the width grew from 10.0 to 21.9 px. In each of the four cities, roads with three or more lanes had the widest OSM predictions (`results/e_a1_width/width_targets.csv`). From threshold 0.5 to 0.8, the OSM width fell from 9.0 to 5.2 px, and 66% of its skeleton pixels near centerlines remained. The DeepGlobe width fell from 12.7 to 11.7 px. On Vegas, no probability of the OSM arm exceeded 0.9, and its highest probability averaged 0.884 (Table A36). On the other cities, the highest probability averaged 0.963 to 0.975. Of the DeepGlobe road pixels, 77% to 82% exceeded 0.9. The OSM predictions thus have a core about as wide as the training lines, and their probability falls slowly beside it. Label misregistration and the Dice term of the loss are candidate causes of this profile.

Table A35. Median local width (px) of the predicted roads and the 3 m test labels by the SpaceNet lane count of the nearest centerline, mean ± SD over the 12 combinations of run and target of each arm. The columns 0.5 to 0.8 are thresholds. Skeleton pixels gives the mean number of skeleton pixels within 5 m of a centerline at thresholds 0.5 and 0.8 over these 12 combinations.

<!-- table: e_a1_width: width -->
| Group | Lanes | Skeleton pixels at 0.5 | Skeleton pixels at 0.8 | Label | 0.5 | 0.6 | 0.7 | 0.8 |
|---|---|---|---|---|---|---|---|---|
| OSM | 1 | 82,418 | 41,314 | 4.7 ± 0.2 | 8.3 ± 1.7 | 7.5 ± 1.0 | 6.3 ± 1.0 | 4.8 ± 0.4 |
| OSM | 2 | 683,497 | 466,669 | 4.7 ± 0.2 | 8.8 ± 1.9 | 8.1 ± 1.8 | 7.0 ± 1.3 | 5.2 ± 0.9 |
| OSM | 3 or more | 134,988 | 85,610 | 4.7 ± 0.2 | 10.7 ± 2.8 | 9.5 ± 2.4 | 8.2 ± 1.8 | 5.6 ± 1.1 |
| OSM | All | 900,903 | 593,593 | 4.7 ± 0.2 | 9.0 ± 2.1 | 8.1 ± 1.8 | 7.1 ± 1.2 | 5.2 ± 0.9 |
| DeepGlobe | 1 | 153,987 | 144,186 | 4.7 ± 0.2 | 10.0 ± 2.3 | 9.9 ± 2.3 | 9.8 ± 2.2 | 9.1 ± 2.1 |
| DeepGlobe | 2 | 877,280 | 853,450 | 4.7 ± 0.2 | 12.6 ± 3.7 | 12.5 ± 3.7 | 12.1 ± 3.4 | 11.7 ± 3.3 |
| DeepGlobe | 3 or more | 137,331 | 140,862 | 4.7 ± 0.2 | 21.9 ± 4.6 | 21.1 ± 4.5 | 20.5 ± 4.3 | 19.4 ± 3.7 |
| DeepGlobe | All | 1,168,598 | 1,138,498 | 4.7 ± 0.2 | 12.7 ± 3.8 | 12.5 ± 3.8 | 12.2 ± 3.6 | 11.7 ± 3.3 |
<!-- /table -->

Table A36. Share of the predicted road pixels (probability above 0.5) whose probability exceeds 0.7, 0.8, and 0.9, and the highest probability, mean ± SD over the three seeds.

<!-- table: e_a1_width: probabilities -->
| Group | Target | Above 0.7 | Above 0.8 | Above 0.9 | Highest probability |
|---|---|---|---|---|---|
| OSM | Vegas | 0.68 ± 0.02 | 0.33 ± 0.02 | 0.00 ± 0.00 | 0.884 ± 0.016 |
| OSM | Paris | 0.64 ± 0.04 | 0.32 ± 0.09 | 0.04 ± 0.02 | 0.963 ± 0.002 |
| OSM | Shanghai | 0.68 ± 0.03 | 0.41 ± 0.04 | 0.10 ± 0.03 | 0.973 ± 0.004 |
| OSM | Khartoum | 0.72 ± 0.08 | 0.52 ± 0.13 | 0.24 ± 0.11 | 0.975 ± 0.005 |
| DeepGlobe | Vegas | 0.95 ± 0.00 | 0.91 ± 0.01 | 0.82 ± 0.02 | 1.000 ± 0.000 |
| DeepGlobe | Paris | 0.94 ± 0.00 | 0.89 ± 0.00 | 0.79 ± 0.01 | 1.000 ± 0.000 |
| DeepGlobe | Shanghai | 0.93 ± 0.00 | 0.87 ± 0.01 | 0.77 ± 0.03 | 1.000 ± 0.000 |
| DeepGlobe | Khartoum | 0.93 ± 0.01 | 0.88 ± 0.01 | 0.77 ± 0.03 | 1.000 ± 0.000 |
<!-- /table -->

### A.13 E-A9: Dice Term and Predicted Width

The width analysis of Appendix A.12 left the cause of the extra width open. E-A9 retrained the OSM arm of E-A1 without the Dice term of the loss, so only the BCE remained. Every other setting and the training chips matched E-A1. We preregistered E-A9 as exploratory before its first run (`docs/preregistration.md`). Each BCE-only run forms a pair with the E-A1 run of the same city and seed, 12 pairs in total. Paired t-tests compare the median local width at threshold 0.5 and the pooled IoU against the 3 m test labels, with Holm correction over the two tests.

Without the Dice term, the OSM arm predicted narrower roads at threshold 0.5 and lost most of its IoU (Table A37). The median local width fell from 8.96 to 2.40 px, by 6.55 px [-8.41, -4.70] (t(11) = -7.77, p < .001 after Holm correction, d_z = -2.24). The pooled IoU fell from 0.220 to 0.035, by 0.185 [-0.214, -0.156] (t(11) = -14.20, p < .001, d_z = -4.10). All 12 pairs entered both tests, and both outcomes fell in each of the four cities (Table A38). The BCE-only roads were narrower than the 3 m test labels, which measure 4.7 px with the same estimator.

Few pixels of the BCE-only arm passed 0.5. Its highest probability averaged 0.518 on Vegas and 0.728 to 0.766 on the other cities, against 0.884 to 0.975 with the Dice term (Table A40). At 0.5, it kept a mean of 116,046 skeleton pixels within 5 m of a centerline, against 900,903 with the Dice term (Table A39). Its pixel recall was 0.017 to 0.052, against 0.243 to 0.567, and its pixel precision was 0.544 to 0.645, against 0.308 to 0.451 (Table A41).

We therefore added a post-hoc analysis of the widths at the thresholds 0.1 to 0.5 (Table A42). It enters no test. The BCE-only arm kept 794,862 skeleton pixels near centerlines at 0.3 and 1,041,320 at 0.2 (`results/e_a9_width_low/width.csv`). These counts bracket the 900,903 pixels of the Dice arm at 0.5. At 0.3 and 0.2, the median width of the BCE-only arm was 6.5 and 9.6 px, against 9.0 px for the Dice arm at 0.5. From 0.1 to 0.5, the BCE-only width fell from 14.4 to 2.4 px, and the width of the Dice arm fell from 13.1 to 9.0 px.

The Dice term thus raised the probabilities of the predicted roads, so that more of their pixels passed 0.5. Removing it narrowed the roads at 0.5 mainly by lowering these probabilities. At similar skeleton counts, the BCE-only roads were 1.4 to 2.0 times as wide as the labels. At thresholds tuned on validation data, the BCE-only arm recovered its IoU, and the widths of the two arms differed by -0.08 px [-0.52, 0.37] at the selected checkpoints and by -0.57 px [-0.92, -0.22] at step 20,000 (Appendix A.14). The errors of the OSM labels account for most of the extra width (Appendix A.15).

Table A37. Paired comparison of BCE only and BCE + Dice, the OSM arm of E-A1, over 12 pairs of runs with the same city and seed. The difference is BCE only minus BCE + Dice, with its 95% CI. d_z divides the mean difference by the SD of the differences.

<!-- table: e_a9_width: comparison -->
| Outcome | Pairs | BCE only | BCE + Dice | Difference [95% CI] | t | df | p (Holm) | d_z |
|---|---|---|---|---|---|---|---|---|
| Median width at 0.5 (px) | 12 | 2.40 | 8.96 | -6.55 [-8.41, -4.70] | -7.77 | 11 | < .001 | -2.24 |
| Pooled IoU | 12 | 0.035 | 0.220 | -0.185 [-0.214, -0.156] | -14.20 | 11 | < .001 | -4.10 |
<!-- /table -->

Table A38. Median local width at threshold 0.5 and pooled IoU against the 3 m test labels per test city, mean ± SD over the three seeds.

<!-- table: e_a9_width: comparison by target -->
| Target | Median width at 0.5 (px), BCE only | Median width at 0.5 (px), BCE + Dice | Pooled IoU, BCE only | Pooled IoU, BCE + Dice |
|---|---|---|---|---|
| Vegas | 1.00 ± 0.00 | 12.15 ± 0.74 | 0.017 ± 0.021 | 0.249 ± 0.012 |
| Paris | 2.61 ± 0.68 | 8.30 ± 0.61 | 0.050 ± 0.013 | 0.266 ± 0.014 |
| Shanghai | 3.00 ± 0.00 | 8.06 ± 0.88 | 0.022 ± 0.006 | 0.178 ± 0.006 |
| Khartoum | 3.00 ± 0.00 | 7.31 ± 0.55 | 0.050 ± 0.024 | 0.186 ± 0.017 |
<!-- /table -->

Table A39. Median local width (px) of the predicted roads and the 3 m test labels by the SpaceNet lane count of the nearest centerline, as in Table A35, mean ± SD over the 12 combinations of run and target of each arm. A mean covers the combinations with skeleton pixels in the bin, and (n = k) gives their number when it is below 12. A cell reads none when no combination has any.

<!-- table: e_a9_width: width -->
| Group | Lanes | Skeleton pixels at 0.5 | Skeleton pixels at 0.8 | Label | 0.5 | 0.6 | 0.7 | 0.8 |
|---|---|---|---|---|---|---|---|---|
| BCE only | 1 | 7,986 | 0 | 4.7 ± 0.2 | 2.4 ± 0.9 | 1.5 ± 0.7 (n = 9) | 1.0 ± 0.0 (n = 8) | none |
| BCE only | 2 | 97,529 | 1 | 4.7 ± 0.2 | 2.5 ± 0.9 | 1.7 ± 0.8 (n = 9) | 1.0 ± 0.0 (n = 9) | 1.0 ± 0.0 (n = 2) |
| BCE only | 3 or more | 10,532 | 0 | 4.7 ± 0.2 | 2.6 ± 1.1 | 1.7 ± 0.8 (n = 9) | 1.0 ± 0.0 (n = 7) | none |
| BCE only | All | 116,046 | 1 | 4.7 ± 0.2 | 2.4 ± 0.9 | 1.8 ± 0.8 (n = 9) | 1.0 ± 0.0 (n = 9) | 1.0 ± 0.0 (n = 2) |
| BCE + Dice | 1 | 82,418 | 41,314 | 4.7 ± 0.2 | 8.3 ± 1.7 | 7.5 ± 1.0 | 6.3 ± 1.0 | 4.8 ± 0.4 |
| BCE + Dice | 2 | 683,497 | 466,669 | 4.7 ± 0.2 | 8.8 ± 1.9 | 8.1 ± 1.8 | 7.0 ± 1.3 | 5.2 ± 0.9 |
| BCE + Dice | 3 or more | 134,988 | 85,610 | 4.7 ± 0.2 | 10.7 ± 2.8 | 9.5 ± 2.4 | 8.2 ± 1.8 | 5.6 ± 1.1 |
| BCE + Dice | All | 900,903 | 593,593 | 4.7 ± 0.2 | 9.0 ± 2.1 | 8.1 ± 1.8 | 7.1 ± 1.2 | 5.2 ± 0.9 |
<!-- /table -->

Table A40. Share of the predicted road pixels (probability above 0.5) whose probability exceeds 0.7, 0.8, and 0.9, and the highest probability, as in Table A36, mean ± SD over the three seeds.

<!-- table: e_a9_width: probabilities -->
| Group | Target | Above 0.7 | Above 0.8 | Above 0.9 | Highest probability |
|---|---|---|---|---|---|
| BCE only | Vegas | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.518 ± 0.010 |
| BCE only | Paris | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.763 ± 0.047 |
| BCE only | Shanghai | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.728 ± 0.026 |
| BCE only | Khartoum | 0.03 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.766 ± 0.051 |
| BCE + Dice | Vegas | 0.68 ± 0.02 | 0.33 ± 0.02 | 0.00 ± 0.00 | 0.884 ± 0.016 |
| BCE + Dice | Paris | 0.64 ± 0.04 | 0.32 ± 0.09 | 0.04 ± 0.02 | 0.963 ± 0.002 |
| BCE + Dice | Shanghai | 0.68 ± 0.03 | 0.41 ± 0.04 | 0.10 ± 0.03 | 0.973 ± 0.004 |
| BCE + Dice | Khartoum | 0.72 ± 0.08 | 0.52 ± 0.13 | 0.24 ± 0.11 | 0.975 ± 0.005 |
<!-- /table -->

Table A41. Secondary metrics of BCE only and BCE + Dice per test target, mean ± SD over the three seeds.

<!-- table: e_a9: secondary metrics -->
| Group | Target | Mean tile IoU | Pixel precision | Pixel recall | Completeness | Correctness | Quality | clDice | Predicted width (px) | Label width (px) |
|---|---|---|---|---|---|---|---|---|---|---|
| BCE only | Vegas | 0.017 ± 0.021 | 0.544 ± 0.071 | 0.017 ± 0.022 | 0.051 ± 0.051 | 0.685 ± 0.082 | 0.038 ± 0.045 | 0.036 ± 0.044 | 2.610 ± 0.382 | 5.122 ± 0.000 |
| BCE only | Paris | 0.028 ± 0.009 | 0.627 ± 0.034 | 0.052 ± 0.014 | 0.120 ± 0.030 | 0.805 ± 0.033 | 0.090 ± 0.022 | 0.104 ± 0.026 | 4.156 ± 0.199 | 5.612 ± 0.000 |
| BCE only | Shanghai | 0.016 ± 0.005 | 0.630 ± 0.028 | 0.022 ± 0.006 | 0.049 ± 0.012 | 0.771 ± 0.026 | 0.038 ± 0.009 | 0.052 ± 0.013 | 3.741 ± 0.206 | 5.412 ± 0.000 |
| BCE only | Khartoum | 0.044 ± 0.020 | 0.645 ± 0.040 | 0.051 ± 0.026 | 0.092 ± 0.040 | 0.838 ± 0.034 | 0.077 ± 0.034 | 0.108 ± 0.050 | 4.311 ± 0.426 | 5.124 ± 0.000 |
| BCE + Dice | Vegas | 0.246 ± 0.013 | 0.308 ± 0.011 | 0.567 ± 0.057 | 0.426 ± 0.057 | 0.612 ± 0.025 | 0.332 ± 0.040 | 0.520 ± 0.035 | 13.903 ± 0.061 | 5.122 ± 0.000 |
| BCE + Dice | Paris | 0.171 ± 0.008 | 0.445 ± 0.010 | 0.397 ± 0.027 | 0.380 ± 0.023 | 0.747 ± 0.036 | 0.330 ± 0.024 | 0.495 ± 0.029 | 10.188 ± 0.245 | 5.612 ± 0.000 |
| BCE + Dice | Shanghai | 0.150 ± 0.009 | 0.343 ± 0.028 | 0.272 ± 0.029 | 0.255 ± 0.020 | 0.580 ± 0.029 | 0.211 ± 0.012 | 0.354 ± 0.014 | 10.128 ± 0.959 | 5.412 ± 0.000 |
| BCE + Dice | Khartoum | 0.165 ± 0.016 | 0.451 ± 0.028 | 0.243 ± 0.036 | 0.236 ± 0.030 | 0.727 ± 0.038 | 0.210 ± 0.022 | 0.357 ± 0.031 | 8.846 ± 0.413 | 5.124 ± 0.000 |
<!-- /table -->

Table A42. Median local width (px) of the predicted roads and the 3 m test labels at the thresholds 0.1 to 0.5 (post-hoc analysis), as in Table A39, mean ± SD over the 12 combinations of run and target of each arm. Skeleton pixels gives the mean number of skeleton pixels within 5 m of a centerline at thresholds 0.1 and 0.5 over these 12 combinations.

<!-- table: e_a9_width_low: width -->
| Group | Lanes | Skeleton pixels at 0.1 | Skeleton pixels at 0.5 | Label | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 |
|---|---|---|---|---|---|---|---|---|---|
| BCE only | 1 | 170,400 | 7,986 | 4.7 ± 0.2 | 13.6 ± 1.7 | 8.9 ± 0.9 | 5.9 ± 0.8 | 3.7 ± 0.8 | 2.4 ± 0.9 |
| BCE only | 2 | 968,823 | 97,529 | 4.7 ± 0.2 | 14.3 ± 1.4 | 9.6 ± 1.0 | 6.5 ± 0.7 | 4.1 ± 0.7 | 2.5 ± 0.9 |
| BCE only | 3 or more | 137,202 | 10,532 | 4.7 ± 0.2 | 18.1 ± 3.6 | 11.6 ± 1.5 | 7.2 ± 0.8 | 4.2 ± 1.0 | 2.6 ± 1.1 |
| BCE only | All | 1,276,426 | 116,046 | 4.7 ± 0.2 | 14.4 ± 1.7 | 9.6 ± 1.1 | 6.5 ± 0.7 | 4.2 ± 0.7 | 2.4 ± 0.9 |
| BCE + Dice | 1 | 118,384 | 82,418 | 4.7 ± 0.2 | 12.4 ± 2.1 | 10.6 ± 2.0 | 10.0 ± 1.8 | 9.0 ± 1.7 | 8.3 ± 1.7 |
| BCE + Dice | 2 | 815,907 | 683,497 | 4.7 ± 0.2 | 12.9 ± 2.6 | 11.3 ± 2.3 | 10.4 ± 2.2 | 9.7 ± 2.1 | 8.8 ± 1.9 |
| BCE + Dice | 3 or more | 137,705 | 134,988 | 4.7 ± 0.2 | 16.2 ± 5.4 | 14.0 ± 4.3 | 12.8 ± 3.8 | 11.6 ± 3.4 | 10.7 ± 2.8 |
| BCE + Dice | All | 1,071,996 | 900,903 | 4.7 ± 0.2 | 13.1 ± 2.7 | 11.4 ± 2.4 | 10.5 ± 2.3 | 9.8 ± 2.0 | 9.0 ± 2.1 |
<!-- /table -->

### A.14 Thresholds Tuned on Validation Data

Track A compared every arm at the probability threshold 0.5. Such a comparison mixes two properties of an arm: how well its probabilities separate road from background, and how high they are. We therefore repeated the comparisons at a threshold that each run tunes on its validation tiles. We preregistered this analysis as exploratory after the E-A9 results and before its first run (`docs/preregistration.md`). The tuned threshold of a run is the value among 0.01, 0.02, ..., 0.99 with the highest pooled IoU on its validation tiles. These tiles also selected the checkpoint of the run. They carry the 3 m human labels, also for the arms trained on OSM, and those of the DeepGlobe arm carry its surface labels. The test tiles play no part. For calibrated probabilities, the threshold with the highest F1 score equals half of this score (Lipton et al., 2014). The pooled IoU rises with the pooled F1 score, so a run with a low IoU should have a tuned threshold well below 0.5.

With tuned thresholds, the BCE-only arm recovered its IoU, and both arms predicted roads of similar width (Table A43). Its pooled IoU was 0.240, against 0.035 at 0.5 (Table A37). It exceeded the Dice arm by 0.017 [0.003, 0.031] (t(11) = 2.65, unadjusted p = .022, Holm p = .045, d_z = 0.77). The median local width was 9.38 px for the BCE-only arm and 9.46 px for the Dice arm. We found no statistically significant difference in width (-0.08 px [-0.52, 0.37], t(11) = -0.38, p = .714, d_z = -0.11). The sensitivity check with the checkpoints of step 20,000 found a small difference (Table A45). The BCE-only arm predicted narrower roads by 0.57 px (-0.57 [-0.92, -0.22], t(11) = -3.63, Holm p = .004, d_z = -1.05). Its IoU was higher by 0.018 [0.012, 0.024] (t(11) = 6.27, Holm p < .001, d_z = 1.81).

The Dice term explains at most a small part of the extra width. The Dice arm exceeded the test labels (4.7 px) by 4.8 px with the selected checkpoints and by 5.4 px at step 20,000. The CIs exclude differences between the arms above 0.52 px and 0.92 px, respectively. The Dice term raises the probabilities of the predicted roads. The narrow roads and the low IoU of the BCE-only arm at 0.5 followed from its lower probabilities.

The tuned thresholds of the BCE-only arm lay close to the values expected for calibrated probabilities (Table A46). Its runs tuned to 0.18 to 0.25, and each value differs from half of the F1 score of its run by at most 0.031. Without tuning, this arm lost most of its IoU: tuning raised its mean validation IoU from 0.110 to 0.266. With the Dice term, the threshold mattered little for the IoU. Over all rows of Table A46 with this term, tuning raised the validation IoU of a run by at most 0.018.

At the selected checkpoints, every arm with the Dice term tuned to a mean threshold above half of its F1 score, between 0.36 and 0.88. Two causes may contribute. Training with the soft Dice loss may bias the predicted volume when the labels are uncertain (Bertels et al., 2021). The checkpoints were also selected by the validation IoU at 0.5, which favors checkpoints with high probabilities. The OSM arm of E-A1 points to the selection. At step 20,000, it tuned to 0.21, close to half of its F1 score (0.20), against 0.45 at its selected checkpoints. M3 and M5 had the highest thresholds, with means of 0.87 and 0.88. Both leave uncertain pixels out of the loss: M3 a band beside each road, and M5 the unlabeled pixels above a low teacher probability. A potential explanation is that the loss then no longer lowers the probabilities there.

We repeated the tests of E-A1, E-A3, E-A5, E-A7, and E-A8 at the tuned thresholds (Table A47). One hypothesis decision changed. In E-A8, the completeness gain of H2d fell from 0.039 to 0.009 [-0.000, 0.018] at the run level (t(6.9) = 2.35, p = .052, d = 1.35), so the replication no longer supported H2d. Its correctness gain rose from 0.040 to 0.065 [0.039, 0.091]. At the chip level, H2d kept its support, with completeness gains of 0.009 [0.005, 0.012] in E-A8 and 0.007 [0.002, 0.011] in E-A3. The size of the completeness gain therefore depends on the threshold. Two further run-level tests of E-A3 crossed the significance level without changing a hypothesis decision. The Satlas encoder no longer lowered APLS (p = .043 at 0.5, p = .087 tuned), and the date-matched labels lowered relaxed F1 (p = .066 at 0.5, p = .040 tuned). The decision on H1 stayed the same. The OSM arm led on Vegas by 0.046 [0.043, 0.050] in tile IoU, and the DeepGlobe arm led on the other four targets.

Table A43. Paired comparison of BCE only and BCE + Dice at the tuned threshold of each run, as in Table A37.

<!-- table: e_a9_tuned: comparison -->
| Outcome | Pairs | BCE only | BCE + Dice | Difference [95% CI] | t | df | p (Holm) | d_z |
|---|---|---|---|---|---|---|---|---|
| Median width at the tuned threshold (px) | 12 | 9.38 | 9.46 | -0.08 [-0.52, 0.37] | -0.38 | 11 | .714 | -0.11 |
| Pooled IoU | 12 | 0.240 | 0.223 | 0.017 [0.003, 0.031] | 2.65 | 11 | .045 | 0.77 |
<!-- /table -->

Table A44. Median local width and pooled IoU against the 3 m test labels at the tuned threshold of each run per test city, mean ± SD over the three seeds.

<!-- table: e_a9_tuned: comparison by target -->
| Target | Median width at the tuned threshold (px), BCE only | Median width at the tuned threshold (px), BCE + Dice | Pooled IoU, BCE only | Pooled IoU, BCE + Dice |
|---|---|---|---|---|
| Vegas | 11.74 ± 0.63 | 11.54 ± 0.33 | 0.265 ± 0.004 | 0.250 ± 0.013 |
| Paris | 8.65 ± 0.61 | 8.65 ± 0.61 | 0.309 ± 0.004 | 0.268 ± 0.014 |
| Shanghai | 8.14 ± 0.78 | 8.65 ± 0.61 | 0.176 ± 0.016 | 0.180 ± 0.007 |
| Khartoum | 9.00 ± 0.00 | 9.00 ± 0.00 | 0.210 ± 0.031 | 0.194 ± 0.015 |
<!-- /table -->

Table A45. Sensitivity check of Table A43 with the checkpoints of step 20,000 of both arms.

<!-- table: e_a9_tuned_last: comparison -->
| Outcome | Pairs | BCE only | BCE + Dice | Difference [95% CI] | t | df | p (Holm) | d_z |
|---|---|---|---|---|---|---|---|---|
| Median width at the tuned threshold (px) | 12 | 9.51 | 10.08 | -0.57 [-0.92, -0.22] | -3.63 | 11 | .004 | -1.05 |
| Pooled IoU | 12 | 0.239 | 0.221 | 0.018 [0.012, 0.024] | 6.27 | 11 | < .001 | 1.81 |
<!-- /table -->

Table A46. Tuned threshold of each Track A arm, and the pooled validation IoU at 0.5 and at the tuned threshold, mean ± SD over the runs. Range gives the lowest and the highest tuned threshold. Half of F1 is the threshold expected for calibrated probabilities, computed from the pooled validation IoU at the tuned threshold. The rows with step 20,000 use the final checkpoint of each run, and the other rows the checkpoint with the highest validation IoU at 0.5.

<!-- table: tuned: thresholds -->
| Arm | Runs | Tuned threshold | Range | Half of F1 | Validation IoU at 0.5 | Validation IoU at the tuned threshold |
|---|---|---|---|---|---|---|
| OSM (E-A1) | 12 | 0.45 ± 0.06 | 0.33 to 0.56 | 0.21 ± 0.02 | 0.271 ± 0.025 | 0.272 ± 0.025 |
| OSM (E-A1), step 20,000 | 12 | 0.21 ± 0.05 | 0.11 to 0.31 | 0.20 ± 0.02 | 0.246 ± 0.031 | 0.255 ± 0.028 |
| DeepGlobe (E-A1) | 3 | 0.43 ± 0.03 | 0.40 to 0.45 | 0.38 ± 0.00 | 0.603 ± 0.002 | 0.603 ± 0.002 |
| BCE only (E-A9) | 12 | 0.22 ± 0.03 | 0.18 to 0.25 | 0.21 ± 0.02 | 0.110 ± 0.063 | 0.266 ± 0.031 |
| BCE only (E-A9), step 20,000 | 12 | 0.20 ± 0.02 | 0.17 to 0.22 | 0.20 ± 0.02 | 0.100 ± 0.058 | 0.256 ± 0.027 |
| B0 | 9 | 0.42 ± 0.05 | 0.36 to 0.49 | 0.22 ± 0.00 | 0.281 ± 0.004 | 0.282 ± 0.004 |
| B0+M1 | 3 | 0.38 ± 0.09 | 0.30 to 0.47 | 0.22 ± 0.00 | 0.277 ± 0.005 | 0.281 ± 0.003 |
| B0+RS | 3 | 0.42 ± 0.02 | 0.40 to 0.44 | 0.22 ± 0.00 | 0.280 ± 0.000 | 0.281 ± 0.000 |
| B0+M2 | 3 | 0.41 ± 0.01 | 0.40 to 0.42 | 0.22 ± 0.00 | 0.273 ± 0.003 | 0.275 ± 0.002 |
| B0+M3 | 3 | 0.87 ± 0.01 | 0.86 to 0.87 | 0.20 ± 0.00 | 0.235 ± 0.001 | 0.245 ± 0.001 |
| B0+M4 | 3 | 0.38 ± 0.09 | 0.31 to 0.48 | 0.19 ± 0.00 | 0.239 ± 0.002 | 0.241 ± 0.002 |
| B0+M5 | 9 | 0.88 ± 0.07 | 0.72 to 0.94 | 0.23 ± 0.00 | 0.288 ± 0.004 | 0.294 ± 0.004 |
| B0+M6 | 3 | 0.48 ± 0.01 | 0.47 to 0.49 | 0.23 ± 0.00 | 0.294 ± 0.001 | 0.294 ± 0.001 |
| 1% human labels | 3 | 0.42 ± 0.06 | 0.36 to 0.48 | 0.26 ± 0.00 | 0.352 ± 0.003 | 0.353 ± 0.003 |
| 5% human labels | 3 | 0.36 ± 0.03 | 0.34 to 0.39 | 0.27 ± 0.00 | 0.369 ± 0.003 | 0.371 ± 0.003 |
| 10% human labels | 3 | 0.37 ± 0.03 | 0.35 to 0.40 | 0.27 ± 0.00 | 0.373 ± 0.003 | 0.374 ± 0.004 |
| Human labels | 3 | 0.48 ± 0.09 | 0.39 to 0.57 | 0.30 ± 0.00 | 0.432 ± 0.002 | 0.433 ± 0.002 |
<!-- /table -->

Table A47. Tests of E-A1, E-A3, E-A5, E-A7, and E-A8 at the threshold 0.5 and at the tuned thresholds. Each cell gives the mean difference with its 95% CI. The unit is the chip or tile (Chips) or the training run (Runs), as in Appendix E. An asterisk marks p < .05 after Holm correction. Changed names the levels at which the decision differs between the two thresholds.

<!-- table: tuned: tests -->
| Experiment | Comparison | Metric | Chips, 0.5 | Chips, tuned | Runs, 0.5 | Runs, tuned | Changed |
|---|---|---|---|---|---|---|---|
| E-A1 | OSM vs DeepGlobe | IoU, Vegas | 0.043 [0.040, 0.046]\* | 0.046 [0.043, 0.050]\* | 0.043 [0.017, 0.070]\* | 0.046 [0.017, 0.075]\* | no |
| E-A1 | OSM vs DeepGlobe | IoU, Paris | -0.060 [-0.078, -0.044]\* | -0.058 [-0.076, -0.042]\* | -0.060 [-0.081, -0.040]\* | -0.058 [-0.078, -0.038]\* | no |
| E-A1 | OSM vs DeepGlobe | IoU, Shanghai | -0.091 [-0.105, -0.078]\* | -0.088 [-0.102, -0.075]\* | -0.091 [-0.110, -0.073]\* | -0.088 [-0.106, -0.070]\* | no |
| E-A1 | OSM vs DeepGlobe | IoU, Khartoum | -0.072 [-0.093, -0.052]\* | -0.064 [-0.085, -0.045]\* | -0.072 [-0.106, -0.037]\* | -0.064 [-0.096, -0.033]\* | no |
| E-A1 | OSM vs DeepGlobe | IoU, Massachusetts | -0.166 [-0.194, -0.144]\* | -0.156 [-0.184, -0.133]\* | -0.166 [-0.252, -0.081]\* | -0.156 [-0.241, -0.070]\* | no |
| E-A3 | B0+RS vs B0 | IoU | 0.006 [0.002, 0.010] | 0.006 [0.002, 0.010] | 0.006 [-0.004, 0.015] | 0.005 [-0.005, 0.016] | no |
| E-A3 | B0+RS vs B0 | APLS | -0.034 [-0.043, -0.026]\* | -0.028 [-0.036, -0.020]\* | -0.034 [-0.047, -0.021]\* | -0.028 [-0.040, -0.016] | runs |
| E-A3 | B0+M2 vs B0 | APLS | -0.018 [-0.025, -0.011]\* | -0.007 [-0.013, 0.000]\* | -0.018 [-0.053, 0.017] | -0.007 [-0.040, 0.027] | no |
| E-A3 | B0+M3 vs B0 | IoU | -0.044 [-0.054, -0.034]\* | -0.045 [-0.052, -0.038]\* | -0.043 [-0.052, -0.035]\* | -0.045 [-0.056, -0.033]\* | no |
| E-A3 | B0+M3 vs B0 | Relaxed F1 | -0.016 [-0.026, -0.004]\* | -0.049 [-0.059, -0.039]\* | -0.015 [-0.049, 0.019] | -0.049 [-0.079, -0.018] | no |
| E-A3 | B0+M4 vs B0 | IoU | -0.051 [-0.059, -0.043]\* | -0.050 [-0.059, -0.043]\* | -0.051 [-0.068, -0.033]\* | -0.050 [-0.067, -0.034]\* | no |
| E-A3 | B0+M4 vs B0 | Relaxed F1 | -0.076 [-0.091, -0.062]\* | -0.073 [-0.088, -0.060]\* | -0.076 [-0.111, -0.041] | -0.074 [-0.102, -0.045]\* | runs |
| E-A3 | B0+M5 vs B0 | Completeness | 0.036 [0.031, 0.041]\* | 0.007 [0.002, 0.011]\* | 0.036 [0.015, 0.056] | 0.007 [-0.013, 0.026] | no |
| E-A3 | B0+M5 vs B0 | Correctness (non-inferiority) | 0.044 [0.035, 0.053] | 0.064 [0.055, 0.074] | 0.044 [0.019, 0.069] | 0.068 [0.048, 0.088] | no |
| E-A3 | B0+M6 vs B0 | IoU | 0.005 [0.002, 0.008]\* | 0.004 [0.002, 0.007]\* | 0.005 [-0.006, 0.017] | 0.005 [-0.008, 0.017] | no |
| E-A3 | B0+M6 vs B0 | Relaxed F1 | 0.012 [0.006, 0.019]\* | 0.011 [0.005, 0.017]\* | 0.013 [-0.006, 0.032] | 0.011 [-0.007, 0.029] | no |
| E-A3 | B0+M6 vs B0 | clDice | 0.019 [0.013, 0.025]\* | 0.016 [0.010, 0.022]\* | 0.019 [-0.002, 0.040] | 0.016 [-0.002, 0.033] | no |
| E-A3 | B0+M6 vs B0 | APLS | -0.004 [-0.009, 0.000] | -0.005 [-0.010, -0.000] | -0.004 [-0.018, 0.009] | -0.005 [-0.020, 0.010] | no |
| E-A5 | 1% human labels vs B0+M5 | IoU | 0.073 [0.065, 0.081]\* | 0.072 [0.063, 0.082]\* | 0.073 [0.063, 0.084]\* | 0.072 [0.062, 0.081]\* | no |
| E-A5 | 1% human labels vs B0+M5 | APLS | 0.053 [0.040, 0.067]\* | 0.076 [0.063, 0.091]\* | 0.053 [0.027, 0.080]\* | 0.076 [0.055, 0.098]\* | no |
| E-A5 | 5% human labels vs B0+M5 | IoU | 0.085 [0.075, 0.094]\* | 0.084 [0.074, 0.095]\* | 0.085 [0.074, 0.096]\* | 0.084 [0.073, 0.095]\* | no |
| E-A5 | 5% human labels vs B0+M5 | APLS | 0.056 [0.042, 0.071]\* | 0.086 [0.071, 0.102]\* | 0.056 [0.034, 0.078]\* | 0.086 [0.067, 0.104]\* | no |
| E-A5 | 10% human labels vs B0+M5 | IoU | 0.092 [0.082, 0.102]\* | 0.091 [0.081, 0.102]\* | 0.092 [0.082, 0.102]\* | 0.091 [0.081, 0.101]\* | no |
| E-A5 | 10% human labels vs B0+M5 | APLS | 0.060 [0.047, 0.075]\* | 0.089 [0.075, 0.105]\* | 0.060 [0.047, 0.072]\* | 0.089 [0.075, 0.102]\* | no |
| E-A7 | Human labels vs B0 | IoU | 0.165 [0.152, 0.180]\* | 0.163 [0.150, 0.177]\* | 0.166 [0.157, 0.175]\* | 0.164 [0.154, 0.174]\* | no |
| E-A7 | Human labels vs B0 | APLS | 0.200 [0.180, 0.221]\* | 0.195 [0.176, 0.216]\* | 0.200 [0.186, 0.214]\* | 0.195 [0.181, 0.210]\* | no |
| E-A7 | Human labels vs B0+M5 | IoU | 0.154 [0.142, 0.167]\* | 0.153 [0.140, 0.167]\* | 0.154 [0.144, 0.164]\* | 0.153 [0.144, 0.162]\* | no |
| E-A7 | Human labels vs B0+M5 | APLS | 0.168 [0.150, 0.187]\* | 0.185 [0.166, 0.204]\* | 0.168 [0.157, 0.178]\* | 0.185 [0.169, 0.200]\* | no |
| E-A7 | Human labels vs 10% human labels | IoU | 0.063 [0.057, 0.069]\* | 0.062 [0.056, 0.068]\* | 0.062 [0.055, 0.069]\* | 0.061 [0.054, 0.068]\* | no |
| E-A7 | Human labels vs 10% human labels | APLS | 0.108 [0.098, 0.119]\* | 0.096 [0.087, 0.106]\* | 0.108 [0.095, 0.122]\* | 0.096 [0.081, 0.112]\* | no |
| E-A8 | B0+M5 vs B0 | Completeness | 0.039 [0.034, 0.043]\* | 0.009 [0.005, 0.012]\* | 0.039 [0.026, 0.052]\* | 0.009 [-0.000, 0.018] | runs |
| E-A8 | B0+M5 vs B0 | Correctness (non-inferiority) | 0.039 [0.031, 0.046] | 0.060 [0.052, 0.068] | 0.040 [0.015, 0.066] | 0.065 [0.039, 0.091] | no |
<!-- /table -->

### A.15 Label Source, Label Offsets, and Predicted Width

Appendix A.13 left the errors of the OSM labels as a candidate cause of the extra width. Two analyses of existing runs address them. We preregistered both as exploratory after the E-A9 results and before they ran (`docs/preregistration.md`).

The first analysis compares B0 with the arm Human labels of E-A7. Both arms share the loss with its Dice term, the recipe, and the training chips, except 12 chips without human labels. Both label sets draw 3 m lines. The estimator of Appendix A.12 measured the width within 5 m of a centerline on the Phase 3 test chips, and Welch's t-test compared the three runs of each arm.

With human labels, the predicted roads were nearly as narrow as the test labels (Table A48). Their median local width was 5.11 px, against 7.63 px for B0. The difference was -2.52 px [-3.72, -1.32] (t(2.5) = -7.58, p = .009, d = -6.19). The 3 m test labels measured 4.66 px with the same estimator, so the OSM labels account for 85% of the extra width of B0. The difference was 2.0 px on roads with one or two lanes and 2.9 px on roads with three or more lanes (Table A50). At the tuned thresholds, the difference was -3.65 px [-5.16, -2.13] (t(2.0) = -10.37, p = .009, d = -8.46; Table A49). This comparison covers every error of the OSM labels: offsets, missing roads, and extra roads.

The second analysis asks whether the offsets of the OSM lines suffice to explain the widths of the BCE-only arm. The BCE is lowest when the prediction equals the probability of a training label given the imagery. The imagery shows the road center and hides the offset of the OSM line. If a model cannot infer this offset, its best prediction at a distance from the road center is the share of the training pixels at this distance that carry a label. We measured this share in whole px from the nearest SpaceNet centerline on the training chips of each LOCO configuration. The implied width at a threshold is twice the distance at which the share falls below the threshold.

The OSM lines lay widely around the road centers (Table A51). On a SpaceNet centerline, 21% to 37% of the training pixels carried an OSM label. At 5 px from the centerline, the share was still 17% to 19%, although the lines are 5 px wide (`results/e_a9_offsets/profiles.csv`). The full width at half maximum (FWHM) of the OSM labels was 10.3 to 18.6 px, against 4.8 to 4.9 px for human labels. The mean predicted probability of the BCE-only arm spread about as far, with a FWHM of 12.3 to 16.7 px per held-out city.

Figure A2 shows the profiles, each divided by its value at the center. In every configuration, the predictions of both arms spread about as far as the OSM labels and far wider than the human labels.

At fixed thresholds, the implied widths matched the median local widths of the BCE-only arm poorly. The mean absolute difference was 3.0 px over the 11 of 20 combinations of threshold and configuration that have an implied width. At 0.1, the implied widths exceeded the measured widths by 2.6 to 4.2 px. At 0.3, they lay 1.2 to 5.6 px below them, and the configuration that holds out Vegas had none. At 0.4 and 0.5, no configuration had an implied width, because every profile starts below 0.4. The BCE-only arm still measured 4.2 and 2.4 px there. A potential explanation is that a profile averages over all centerlines, including the roads that OSM lacks. The local width covers only the roads that a run finds at the threshold.

We expected the largest implied widths for the configuration that holds out Vegas, the city with the smallest median OSM offset. This held for the FWHM (18.6 px) and at 0.1 (19.0 px). At 0.2, the same configuration had the smallest implied width (4.4 px), because its profile starts at the lowest value.

Together, the two analyses point to the OSM labels as the main source of the extra width. The human labels removed most of it, and the offsets of the OSM lines spread the training labels as far as the predictions. The second analysis is descriptive, and it does not separate offsets from missing roads at fixed thresholds.

![Figure A2](../results/e_a9_offsets/figures/profiles.png)

Figure A2. Share of labeled pixels, or mean predicted probability, by the distance from the nearest SpaceNet centerline, divided by the value at the center. Each panel holds out one city. Training labels (OSM) and control labels (3 m human labels) come from the training chips. BCE only and BCE + Dice are the mean of three seeds on the test chips of the held-out city. A pixel is 0.6 m.

Table A48. Median local width of the arm Human labels and B0 on the Phase 3 test chips at threshold 0.5. The difference is Human labels minus B0, with its 95% CI. d divides it by the root of the mean variance of the two arms.

<!-- table: e_a7_width: comparison -->
| Outcome | Runs | Human labels | B0 | Difference [95% CI] | t | df | p (Holm) | d |
|---|---|---|---|---|---|---|---|---|
| Median width at 0.5 (px) | 3 vs 3 | 5.11 | 7.63 | -2.52 [-3.72, -1.32] | -7.58 | 2.5 | .009 | -6.19 |
<!-- /table -->

Table A49. Sensitivity check of Table A48 at the tuned threshold of each run (Appendix A.14).

<!-- table: e_a7_width_tuned: comparison -->
| Outcome | Runs | Human labels | B0 | Difference [95% CI] | t | df | p (Holm) | d |
|---|---|---|---|---|---|---|---|---|
| Median width at the tuned threshold (px) | 3 vs 3 | 5.00 | 8.65 | -3.65 [-5.16, -2.13] | -10.37 | 2.0 | .009 | -8.46 |
<!-- /table -->

Table A50. Median local width (px) of the predicted roads and the 3 m test labels on the Phase 3 test chips by the SpaceNet lane count of the nearest centerline, as in Table A35, mean ± SD over the three runs of each arm.

<!-- table: e_a7_width: width -->
| Group | Lanes | Skeleton pixels at 0.5 | Skeleton pixels at 0.8 | Label | 0.5 | 0.6 | 0.7 | 0.8 |
|---|---|---|---|---|---|---|---|---|
| Human labels | 1 | 249,195 | 235,654 | 4.7 ± 0.0 | 5.0 ± 0.0 | 5.0 ± 0.0 | 5.0 ± 0.0 | 5.0 ± 0.0 |
| Human labels | 2 | 996,862 | 964,911 | 4.7 ± 0.0 | 5.1 ± 0.2 | 5.0 ± 0.0 | 5.0 ± 0.0 | 5.0 ± 0.0 |
| Human labels | 3 or more | 160,313 | 156,406 | 5.0 ± 0.0 | 5.5 ± 0.6 | 5.1 ± 0.2 | 5.0 ± 0.0 | 5.0 ± 0.0 |
| Human labels | All | 2,172,120 | 2,073,886 | 4.7 ± 0.0 | 5.1 ± 0.2 | 5.0 ± 0.0 | 5.0 ± 0.0 | 5.0 ± 0.0 |
| B0 | 1 | 135,534 | 113,014 | 4.7 ± 0.0 | 7.0 ± 0.0 | 7.0 ± 0.0 | 6.2 ± 0.8 | 5.0 ± 0.0 |
| B0 | 2 | 778,113 | 714,670 | 4.7 ± 0.0 | 7.1 ± 0.1 | 7.0 ± 0.0 | 7.0 ± 0.0 | 5.2 ± 0.2 |
| B0 | 3 or more | 154,297 | 145,584 | 5.0 ± 0.0 | 8.4 ± 1.0 | 7.7 ± 1.1 | 7.0 ± 0.0 | 6.1 ± 1.0 |
| B0 | All | 1,563,279 | 1,220,105 | 4.7 ± 0.0 | 7.6 ± 0.5 | 7.0 ± 0.0 | 7.0 ± 0.0 | 5.0 ± 0.0 |
<!-- /table -->

Table A51. Width (px) around the SpaceNet centerlines that the training labels imply, and median local width of the predicted roads (Table A42), at the thresholds 0.1 to 0.5. Control labels are the 3 m human labels of the training chips. The value at the center is the share of labeled pixels on the centerline, or the mean predicted probability there. FWHM is the full width at half of this value. The rows of the arms give the mean ± SD over the three seeds, and All gives the mean ± SD over the four configurations or the 12 runs.

<!-- table: e_a9_offsets: spread -->
| Held out | Source | Value at the center | FWHM (px) | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 |
|---|---|---|---|---|---|---|---|---|
| Vegas | Control labels | 1.00 | 4.8 | 5.9 | 5.6 | 5.3 | 5.1 | 4.8 |
| Vegas | Training labels | 0.21 | 18.6 | 19.0 | 4.4 | none | none | none |
| Vegas | BCE only | 0.25 ± 0.01 | 16.7 ± 0.5 | 16.1 ± 0.7 | 11.0 ± 0.0 | 7.0 ± 0.0 | 4.4 ± 0.8 | 1.0 ± 0.0 |
| Vegas | BCE + Dice | 0.49 ± 0.04 | 16.5 ± 0.4 | 17.3 ± 0.6 | 15.2 ± 0.3 | 14.3 ± 0.7 | 13.0 ± 0.0 | 12.2 ± 0.7 |
| Paris | Control labels | 1.00 | 4.9 | 5.9 | 5.6 | 5.4 | 5.1 | 4.9 |
| Paris | Training labels | 0.32 | 11.2 | 16.8 | 8.1 | 1.4 | none | none |
| Paris | BCE only | 0.24 ± 0.01 | 12.3 ± 0.9 | 13.3 ± 1.4 | 8.9 ± 0.9 | 5.9 ± 0.5 | 3.5 ± 0.0 | 2.6 ± 0.7 |
| Paris | BCE + Dice | 0.37 ± 0.02 | 10.8 ± 0.4 | 12.2 ± 0.8 | 10.7 ± 0.4 | 9.7 ± 0.7 | 9.0 ± 0.0 | 8.3 ± 0.6 |
| Shanghai | Control labels | 1.00 | 4.9 | 5.9 | 5.6 | 5.4 | 5.1 | 4.9 |
| Shanghai | Training labels | 0.37 | 10.3 | 17.8 | 9.4 | 5.0 | none | none |
| Shanghai | BCE only | 0.15 ± 0.03 | 15.6 ± 2.2 | 13.6 ± 2.3 | 9.2 ± 1.4 | 6.2 ± 0.8 | 3.9 ± 0.7 | 3.0 ± 0.0 |
| Shanghai | BCE + Dice | 0.27 ± 0.02 | 11.6 ± 0.6 | 11.9 ± 0.4 | 10.5 ± 0.6 | 9.1 ± 0.1 | 9.0 ± 0.0 | 8.1 ± 0.9 |
| Khartoum | Control labels | 1.00 | 4.9 | 5.9 | 5.6 | 5.4 | 5.1 | 4.9 |
| Khartoum | Training labels | 0.32 | 11.2 | 16.9 | 8.1 | 1.4 | none | none |
| Khartoum | BCE only | 0.17 ± 0.04 | 14.0 ± 1.3 | 14.3 ± 1.2 | 9.3 ± 0.4 | 7.0 ± 0.0 | 4.9 ± 0.2 | 3.0 ± 0.0 |
| Khartoum | BCE + Dice | 0.25 ± 0.04 | 10.3 ± 0.6 | 10.9 ± 0.2 | 9.1 ± 0.1 | 9.0 ± 0.0 | 8.1 ± 0.9 | 7.3 ± 0.5 |
| All | Control labels | 1.00 ± 0.00 | 4.8 ± 0.0 | 5.9 ± 0.0 | 5.6 ± 0.0 | 5.4 ± 0.0 | 5.1 ± 0.0 | 4.8 ± 0.0 |
| All | Training labels | 0.30 ± 0.07 | 12.8 ± 3.9 | 17.6 ± 1.0 | 7.5 ± 2.2 | 2.6 ± 2.1 (n = 3) | none | none |
| All | BCE only | 0.21 ± 0.05 | 14.6 ± 2.1 | 14.4 ± 1.7 | 9.6 ± 1.1 | 6.5 ± 0.7 | 4.2 ± 0.7 | 2.4 ± 0.9 |
| All | BCE + Dice | 0.34 ± 0.10 | 12.3 ± 2.6 | 13.1 ± 2.7 | 11.4 ± 2.4 | 10.5 ± 2.3 | 9.8 ± 2.0 | 9.0 ± 2.1 |
<!-- /table -->

## Appendix B: Track B

### B.1 E-B1, E-B2, and E-B4

Table B1. Test tile metrics of the E-B1, E-B2, and E-B4 arms on T2.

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

Table B2. Exploratory tests on T2 with unadjusted p-values.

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

Table B3. Mean layer differences on T2, with BCa bootstrap CIs over groups of 3 × 3 blocks.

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

Table B4. Spurious markings. Each count gives the test blocks per run, averaged over the seeds, where a marking layer holds predicted positives and no labeled positives. The count was added after the results.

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

Table B5. Pooled test metrics on T2.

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

### B.2 E-B3: Synthetic Realism

Table B6. Test tile metrics of the E-B3 variants on T2.

<!-- table: e_b3: chip metrics -->
| Arm | Runs | mIoU | Surface IoU | Line F1 (3 px) | Crossing instance F1 | Stop instance F1 | Arrow instance F1 |
|---|---|---|---|---|---|---|---|
| S full | 1 | 0.079 [0.066, 0.094] | 0.248 [0.225, 0.276] | 0.051 [0.027, 0.088] | 0.000 | 0.001 [0.000, 0.006] | 0.009 [0.003, 0.022] |
| S without textures | 1 | 0.065 [0.054, 0.082] | 0.222 [0.200, 0.252] | 0.053 [0.028, 0.092] | 0.000 | 0.006 [0.002, 0.017] | 0.010 [0.004, 0.023] |
| S without occluders | 1 | 0.076 [0.064, 0.093] | 0.212 [0.189, 0.241] | 0.050 [0.026, 0.086] | 0.000 | 0.000 | 0.004 [0.002, 0.011] |
| S without sensor model | 1 | 0.048 [0.040, 0.058] | 0.176 [0.155, 0.202] | 0.044 [0.023, 0.077] | 0.000 | 0.000 | 0.004 [0.001, 0.008] |
| S without wear | 1 | 0.060 [0.052, 0.071] | 0.236 [0.216, 0.261] | 0.052 [0.027, 0.089] | 0.000 | 0.000 [0.000, 0.001] | 0.007 [0.003, 0.015] |
<!-- /table -->

Table B7. Mean differences of the E-B3 variants from seed 0 of S layered.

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

Table B8. Pooled test metrics of the E-B3 variants.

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

### B.3 Post-Hoc Control of H3a

Table B9. Test tile metrics of the flat heads with the partial-label loss.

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

Table B10. Mean layer differences of the control.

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

Table B11. Spurious markings of the control, counted as in Table B4.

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

Table B12. Pooled test metrics of the control.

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

### B.4 E-B5: SAM 3 Zero-Shot Baseline

Table B13. Test tile metrics of SAM 3 and R layered on T2.

<!-- table: e_b5: chip metrics -->
| Arm | Runs | mIoU | Surface IoU | Line F1 (3 px) | Crossing instance F1 | Stop instance F1 | Arrow instance F1 |
|---|---|---|---|---|---|---|---|
| R layered | 3 | 0.366 [0.349, 0.382] | 0.455 [0.435, 0.479] | 0.191 [0.106, 0.302] | 0.000 | 0.058 [0.022, 0.116] | 0.056 [0.024, 0.116] |
| SAM 3 | 1 | 0.392 [0.376, 0.408] | 0.436 [0.417, 0.458] | 0.310 [0.190, 0.442] | 0.000 | 0.000 | 0.184 [0.086, 0.278] |
| SAM 3 at 0.3 | 1 | 0.320 [0.306, 0.334] | 0.422 [0.408, 0.437] | 0.149 [0.083, 0.237] | 0.000 | 0.000 | 0.211 [0.104, 0.304] |
<!-- /table -->

Table B14. The prompt "road marking" against the union of the marking layers.

<!-- table: e_b5: marking prompt -->
| Arm | Score threshold | Target | Tiles with markings | Pooled IoU | Mean tile IoU | Inference and metrics (s) |
|---|---|---|---|---|---|---|
| SAM 3 | 0.5 | test | 185 | 0.354 | 0.111 | 1721 |
| SAM 3 at 0.3 | 0.3 | test | 417 | 0.268 | 0.048 | 1721 |
<!-- /table -->

Table B15. Spurious markings of SAM 3 and R layered, counted as in Table B4.

<!-- table: e_b5: spurious markings -->
| Arm | Runs | Tiles | Line | Crossing | Stop | Arrow | Any marking layer |
|---|---|---|---|---|---|---|---|
| R layered | 3 | 800 | 106.3 | 66.3 | 50.7 | 129.7 | 230.7 |
| SAM 3 | 1 | 800 | 85.0 | 40.0 | 2.0 | 3.0 | 119.0 |
| SAM 3 at 0.3 | 1 | 800 | 241.0 | 165.0 | 2.0 | 12.0 | 347.0 |
<!-- /table -->

Table B16. Pooled test metrics of SAM 3 and R layered on T2.

<!-- table: e_b5: pooled metrics -->
| Arm | Target | Runs | mIoU | Surface IoU | Line IoU | Crossing IoU | Stop IoU | Arrow IoU | Line F1 (1 px) | Line F1 (3 px) | Crossing instance F1 | Stop instance F1 | Arrow instance F1 | Mean tile mIoU |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R layered | test | 3 | 0.379 ± 0.009 | 0.497 ± 0.020 | 0.820 ± 0.027 | 0.000 ± 0.000 | 0.220 ± 0.052 | 0.357 ± 0.048 | 0.935 ± 0.011 | 0.953 ± 0.011 | 0.000 ± 0.000 | 0.330 ± 0.051 | 0.312 ± 0.044 | 0.366 ± 0.034 |
| SAM 3 | test | 1 | 0.219 | 0.460 | 0.336 | 0.000 | 0.000 | 0.301 | 0.754 | 0.822 | 0.000 | 0.000 | 0.239 | 0.392 |
| SAM 3 at 0.3 | test | 1 | 0.205 | 0.442 | 0.252 | 0.000 | 0.000 | 0.333 | 0.687 | 0.754 | 0.000 | 0.000 | 0.291 | 0.320 |
<!-- /table -->

### B.5 E-B6: Lane-Level Geometry

The lane metrics and the instances wait for the annotation of T1.

Table B17. Lane count accuracy and lane width error of the three pipelines on T1.

<!-- table: e_b6: lane metrics -->
<!-- /table -->

Table B18. Crossings and stop lines of the layer and the gold pipelines on T1.

<!-- table: e_b6: instances -->
<!-- /table -->

Table B19. Conversion of the Dutch block group `zoetermeer/5/3` to SUMO and OpenDRIVE.

<!-- table: e_b6: export -->
| Block group | Blocks | Segments | Measured segments | Stations with lanes | Edges | Lanes | Reimported edges | Reimported lanes | Edges with their lane count | Check |
|---|---|---|---|---|---|---|---|---|---|---|
| zoetermeer/5/3 | 9 | 132 | 82 | 653 of 873 | 213 | 253 | 213 | 253 | 213 of 213 | passed |
<!-- /table -->

### B.6 Gold Test Set T1

The tables of this subsection stay empty until the annotation of T1. `orx ablate --matrix t1_nl --stage eval` evaluates the Track B runs on T1, and `orx report --matrix t1_nl` and `orx report --matrix t1_ch` fill Tables B20 to B29. `orx ablate --matrix e_b5_t1_nl --stage all` repeats E-B5 on T1, and `orx report --matrix e_b5_t1_nl` and `orx report --matrix e_b5_t1_ch` fill Tables B30 to B38.

Table B20. Tile metrics on the Dutch tiles of T1.

<!-- table: t1_nl: chip metrics -->
<!-- /table -->

Table B21. Exploratory tests on the Dutch tiles of T1.

<!-- table: t1_nl: exploratory tests -->
<!-- /table -->

Table B22. Layer differences on the Dutch tiles of T1.

<!-- table: t1_nl: differences -->
<!-- /table -->

Table B23. Spurious markings on the Dutch tiles of T1.

<!-- table: t1_nl: spurious markings -->
<!-- /table -->

Table B24. Pooled metrics on the Dutch tiles of T1.

<!-- table: t1_nl: pooled metrics -->
<!-- /table -->

Table B25. Tile metrics on the Swiss tiles of T1.

<!-- table: t1_ch: chip metrics -->
<!-- /table -->

Table B26. Exploratory tests on the Swiss tiles of T1.

<!-- table: t1_ch: exploratory tests -->
<!-- /table -->

Table B27. Layer differences on the Swiss tiles of T1.

<!-- table: t1_ch: differences -->
<!-- /table -->

Table B28. Spurious markings on the Swiss tiles of T1.

<!-- table: t1_ch: spurious markings -->
<!-- /table -->

Table B29. Pooled metrics on the Swiss tiles of T1.

<!-- table: t1_ch: pooled metrics -->
<!-- /table -->

Table B30. Tile metrics of SAM 3 and R layered on the Dutch tiles of T1.

<!-- table: e_b5_t1_nl: chip metrics -->
<!-- /table -->

Table B31. Exploratory tests of SAM 3 against R layered on the Dutch tiles of T1.

<!-- table: e_b5_t1_nl: exploratory tests -->
<!-- /table -->

Table B32. Spurious markings of SAM 3 and R layered on the Dutch tiles of T1.

<!-- table: e_b5_t1_nl: spurious markings -->
<!-- /table -->

Table B33. Pooled metrics of SAM 3 and R layered on the Dutch tiles of T1.

<!-- table: e_b5_t1_nl: pooled metrics -->
<!-- /table -->

Table B34. Tile metrics of SAM 3 and R layered on the Swiss tiles of T1.

<!-- table: e_b5_t1_ch: chip metrics -->
<!-- /table -->

Table B35. Exploratory tests of SAM 3 against R layered on the Swiss tiles of T1.

<!-- table: e_b5_t1_ch: exploratory tests -->
<!-- /table -->

Table B36. Spurious markings of SAM 3 and R layered on the Swiss tiles of T1.

<!-- table: e_b5_t1_ch: spurious markings -->
<!-- /table -->

Table B37. Pooled metrics of SAM 3 and R layered on the Swiss tiles of T1.

<!-- table: e_b5_t1_ch: pooled metrics -->
<!-- /table -->

Table B38. The prompt "road marking" on T1.

<!-- table: e_b5_t1_nl: marking prompt -->
<!-- /table -->

## Appendix C: Deviations

`docs/progress.md` records every decision and deviation per phase with the exact commands. This appendix lists the deviations that affect the results.

### C.1 Deviations of E-A1 from Bonafilia et al. (2019)

The deviations follow `docs/preregistration.md`.

1. Data scale: each LOCO configuration trains on 2,799 to 3,488 chips of at most 760 px. Meta trained on about 1.8 million tiles of 2048 px.
2. Crop size: 512 px. Meta used 1024 px crops.
3. Imagery source: SpaceNet WorldView-3 chips with a per-chip 2nd to 98th percentile stretch to 8 bit, resampled to 0.6 m. Meta used zoom 15 tiles rendered at 2048 px, about 0.6 m at the equator.
4. Label dates: the OSM labels come from 2026-12-05. The imagery dates from 2015-04-13 (Khartoum) to 2018-02-13 (Moscow).
5. Training geography: five SpaceNet AOIs. Meta trained on OSM worldwide.
6. Test labels: SpaceNet centerlines rasterized as 3 m lines. The paper followed Singh et al. (2018), who dilated the centerlines to 40 px at 0.3 m, about 12 m. Appendix A.9 repeats the evaluation with 12 m lines.
7. DeepGlobe: the DeepGlobe arm trains on 80% of the labeled tiles, and the DeepGlobe test split comes from the original training set.
8. Compute: both arms train for 20,000 steps of batch 8.
9. Massachusetts: the OSM arm averages the 12 runs of four LOCO configurations. The paper evaluated one OSM model. The Massachusetts labels are 5 to 7 m wide, and the OSM training labels are 3 m wide (`docs/data_card.md`).

### C.2 Deviations of E-A1 from the Preregistered Protocol

1. The DeepGlobe run of seed 0 was stopped at step 1,599, because slow data loading left the GPU idle. It was repeated from step 0 with the same seed after the fix. The preregistration allows a repeat only after a software failure.
2. The Massachusetts evaluation of the Paris-held-out run of seed 1 failed with a GPU out-of-memory error. It ran again in a new process with the same checkpoint.
3. The four SpaceNet runs of seed 0 ran at commit 9a8fd7c, and the other 11 runs ran at commit cdba1f8. Both commits read identical arrays from 839 of 839 sampled rasters.
4. The analysis of the predicted width by lane count and threshold (Appendix A.12) was added after the results and enters no hypothesis test.

### C.3 Decisions of E-A3

1. F equals B0, because no component among M1 to M4 and M6 reached a higher seed 0 validation APLS than B0. No leave-one-out arm of F exists, so the hypotheses are tested on the add-one-in comparisons with three seeds.
2. ConvNeXt-T, the selected M1, is not an RS encoder. The Satlas encoder reached the higher validation APLS of the two RS candidates, so H2a tests B0+RS against B0. B0+M1 against B0 is an exploratory test outside the Holm family of 12 tests.
3. The M7 search on a wider grid (Appendix A.10) was added after the E-A3 results and enters no hypothesis test.

### C.4 Decisions of E-A6

1. The split of the absent roads at 10 m from every way (Appendix A.11) was added after the E-A6 results and enters no hypothesis test.

### C.5 Deviations of Track B

1. The preregistration places the cost check after seed 0 of every `e_b` experiment. The batch ran unattended, so the check used the measured times after the batch. Seed 0 of every `e_b` experiment ended 5.43 h after the batch start, and the whole of Phase 5 used 20.30 GPU-hours. The cap of 60 GPU-hours was never reached, so every arm kept three seeds.
2. The count of spurious markings was added after the results.
3. The control of H3a was added after the E-B1 results. Its subsection of the preregistration precedes its first run. The tile mIoU over labeled layers and its exploratory test of H3b were added after the control results.
4. The check of the OpenDRIVE export in CARLA was added after the preregistration of E-B6 and enters no hypothesis test.

### C.6 Deviations of E-A9 from the Preregistered Protocol

1. The widths at the thresholds 0.1 to 0.5 (Table A42) were added after the preregistered results and enter no test.

### C.7 Deviations of the Analyses in Appendices A.14 and A.15

1. Three stages failed at first, because the machine reached its memory commit limit or the parser did not know the stage. Two attempts of a fourth stage were stopped by hand to free memory or to use faster code. We ran all four again. A stage skips finished outputs, so every run entered the analyses once.
2. The probability maps of 23 pairs of an E-A1 run and a city were copied from the evaluation on 12 m labels (Appendix A.9). Both evaluations read the same images. The maps of the pair that both evaluations had computed were identical.
3. The evaluation code changed during the analyses, so that it starts fewer processes. The new code reproduced the 458 validation maps of one run exactly.
4. The mean absolute difference between the implied and the measured widths covers the 11 of 20 combinations with an implied width. With a missing implied width counted as 0 px, the difference is 3.3 px.
5. Figure A2 and the column Half of F1 in Table A46 were added after the preregistration.
6. E-A2, E-A4, E-A6, and the selection of F were not repeated at tuned thresholds.

## Appendix D: Compute

E-A1 used 7.5 GPU-hours, and its evaluation on 12 m labels used 0.33 (Appendix A.9). E-A6, the vectorization test, and the reports of Phase 4 took about 3.5 min on the CPU. The split of the absent roads reran E-A6 in 4.3 min on the CPU (Appendix A.11). The width analysis of E-A1 took 3.6 min for the lane counts and 7.0 min for the widths on the CPU, after a stopped first run of 1.8 min (Appendix A.12). E-A8 shared the machine with other workloads, so its runs took 38 to 76 min, against 20 to 57 min for the same configurations in E-A3. B0 seed 8 stopped with a Windows paging-file error and resumed from its checkpoint at step 1,000. E-A9 used 12.43 GPU-hours (Table D1). Its first attempt failed after 31 min with a Windows paging-file error and a GPU out-of-memory error while other workloads used the memory. The process then hung in the GPU driver for 9.4 h, which Table D1 does not count. Vegas seed 0 resumed from its checkpoints at steps 14,000 and 15,000, and Paris seed 0 restarted from step 0. Other workloads shared the machine, so the full runs of E-A9 took 39 to 85 min. The widths of E-A9 took 5.4 min on the CPU, and the post-hoc widths took 11.6 min. The analyses of Appendices A.14 and A.15 used 3.22 GPU-hours, against about 2 expected in the preregistration. Table D1 adds up the wall time of their stages. Some of these stages shared the GPU with each other and with other workloads.

Table D1. GPU-hours and CPU hours of E-A2 to E-A5, E-A7 to E-A9, and the analyses of Appendices A.14 and A.15.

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
| E-A7 | 2 | 2.20 | 0.00 |
| E-A8 | 3 | 12.09 | 0.00 |
| E-A3 M7 wider grid | 1 | 0.00 | 0.88 |
| E-A9 | 6 | 12.43 | 0.28 |
| Appendices A.14 and A.15 | 20 | 3.22 | 2.36 |
| Total | 47 | 54.71 | 4.39 |
<!-- /table -->

Table D2. GPU-hours and CPU hours of Track B per experiment.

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

## Appendix E: Run-Level Re-Analysis

Each table repeats the tests and exploratory comparisons of one matrix with the training runs as the unit (Section 3.6). Runs gives the number of runs per arm, and SD of runs gives the SD of the run values of each arm. The p column holds Holm-adjusted p-values for the Holm family and unadjusted p-values for exploratory comparisons. The last column repeats the chip-level result. Appendix A.8 holds the run-level tests of E-A8.

Table E1. Run-level tests of H1 on tile IoU (E-A1).

<!-- table: e_a1: seed-level tests -->
| Comparison | Target | Runs | SD of runs | Mean difference [95% CI] | t | df | p (Holm) | Supported | Supported at chip level |
|---|---|---|---|---|---|---|---|---|---|
| OSM vs DeepGlobe | Vegas | 3 vs 3 | 0.013 vs 0.009 | 0.043 [0.017, 0.070] | 4.77 | 3.6 | .020 | yes | yes |
| OSM vs DeepGlobe | Paris | 3 vs 3 | 0.008 vs 0.010 | -0.060 [-0.081, -0.040] | -8.27 | 3.9 | .005 | no | no |
| OSM vs DeepGlobe | Shanghai | 3 vs 3 | 0.009 vs 0.004 | -0.091 [-0.110, -0.073] | -16.22 | 2.8 | .004 | no | no |
| OSM vs DeepGlobe | Khartoum | 3 vs 3 | 0.016 vs 0.005 | -0.072 [-0.106, -0.037] | -7.49 | 2.5 | .020 | no | no |
| OSM vs DeepGlobe | Massachusetts | 12 vs 3 | 0.052 vs 0.044 | -0.166 [-0.252, -0.081] | -5.67 | 3.6 | .020 | no | no |
<!-- /table -->

Table E2. Run-level tests of E-A3.

<!-- table: e_a3: seed-level tests -->
| Hypothesis | Comparison | Metric | Check | Runs | SD of runs | Mean difference [95% CI] | t | df | p | Family | Result | Chip-level result |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| H2a | B0+RS vs B0 | IoU | superiority | 3 vs 3 | 0.004 vs 0.005 | 0.006 [-0.004, 0.015] | 1.56 | 4.0 | .906 | Holm | n.s. | n.s. |
| H2a | B0+RS vs B0 | APLS | superiority | 3 vs 3 | 0.003 vs 0.006 | -0.034 [-0.047, -0.021] | -8.92 | 2.7 | .043 | Holm | favors B0 | favors B0 |
| H2b | B0+M2 vs B0 | APLS | superiority | 3 vs 3 | 0.016 vs 0.006 | -0.018 [-0.053, 0.017] | -1.82 | 2.6 | .906 | Holm | n.s. | favors B0 |
| H2c (M3) | B0+M3 vs B0 | IoU | superiority | 3 vs 3 | 0.003 vs 0.004 | -0.043 [-0.052, -0.035] | -14.75 | 3.3 | .004 | Holm | favors B0 | favors B0 |
| H2c (M3) | B0+M3 vs B0 | Relaxed F1 | superiority | 3 vs 3 | 0.016 vs 0.007 | -0.015 [-0.049, 0.019] | -1.47 | 2.8 | .906 | Holm | n.s. | favors B0 |
| H2c (M4) | B0+M4 vs B0 | IoU | superiority | 3 vs 3 | 0.009 vs 0.005 | -0.051 [-0.068, -0.033] | -8.96 | 3.0 | .031 | Holm | favors B0 | favors B0 |
| H2c (M4) | B0+M4 vs B0 | Relaxed F1 | superiority | 3 vs 3 | 0.016 vs 0.007 | -0.076 [-0.111, -0.041] | -7.42 | 2.7 | .066 | Holm | n.s. | favors B0 |
| H2d | B0+M5 vs B0 | Completeness | superiority | 3 vs 3 | 0.005 vs 0.010 | 0.036 [0.015, 0.056] | 5.62 | 3.0 | .089 | Holm | n.s. | favors B0+M5 |
| H2d | B0+M5 vs B0 | Correctness | noninferiority (0.02) | 3 vs 3 | 0.012 vs 0.011 | 0.044 [0.019, 0.069] | 4.85 | 4.0 |  | Holm | non-inferior | non-inferior |
| H2e | B0+M6 vs B0 | IoU | superiority | 3 vs 3 | 0.001 vs 0.005 | 0.005 [-0.006, 0.017] | 1.77 | 2.3 | .906 | Holm | n.s. | favors B0+M6 |
| H2e | B0+M6 vs B0 | Relaxed F1 | superiority | 3 vs 3 | 0.001 vs 0.008 | 0.013 [-0.006, 0.032] | 2.84 | 2.0 | .620 | Holm | n.s. | favors B0+M6 |
| H2e | B0+M6 vs B0 | clDice | superiority | 3 vs 3 | 0.001 vs 0.009 | 0.019 [-0.002, 0.040] | 3.81 | 2.0 | .425 | Holm | n.s. | favors B0+M6 |
| H2e | B0+M6 vs B0 | APLS | superiority | 3 vs 3 | 0.005 vs 0.006 | -0.004 [-0.018, 0.009] | -0.92 | 4.0 | .906 | Holm | n.s. | n.s. |
|  | B0+M1 vs B0 | IoU | superiority | 3 vs 3 | 0.016 vs 0.005 | -0.010 [-0.047, 0.026] | -1.03 | 2.3 | .396 | exploratory | n.s. | favors B0 |
|  | B0+M1 vs B0 | APLS | superiority | 3 vs 3 | 0.030 vs 0.006 | -0.035 [-0.105, 0.034] | -2.03 | 2.2 | .169 | exploratory | n.s. | favors B0 |
|  | B0 (m7) vs B0 | APLS | superiority | 3 paired | 0.005 vs 0.006 | 0.017 [0.014, 0.020] | 24.20 | 2.0 | .002 | exploratory | favors B0 (m7) | favors B0 (m7) |
|  | B0+M5 (m7) vs B0+M5 | APLS | superiority | 3 paired | 0.003 vs 0.005 | 0.012 [0.008, 0.016] | 12.82 | 2.0 | .006 | exploratory | favors B0+M5 (m7) | favors B0+M5 (m7) |
<!-- /table -->

Table E3. Run-level tests of E-A5.

<!-- table: e_a5: seed-level tests -->
| Hypothesis | Comparison | Metric | Check | Runs | SD of runs | Mean difference [95% CI] | t | df | p | Family | Result | Chip-level result |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
|  | 1% human labels vs B0+M5 | IoU | superiority | 3 vs 3 | 0.004 vs 0.005 | 0.073 [0.063, 0.084] | 20.07 | 3.8 | < .001 | Holm | favors 1% human labels | favors 1% human labels |
|  | 1% human labels vs B0+M5 | APLS | superiority | 3 vs 3 | 0.012 vs 0.005 | 0.053 [0.027, 0.080] | 7.03 | 2.6 | .009 | Holm | favors 1% human labels | favors 1% human labels |
|  | 5% human labels vs B0+M5 | IoU | superiority | 3 vs 3 | 0.005 vs 0.005 | 0.085 [0.074, 0.096] | 21.55 | 4.0 | < .001 | Holm | favors 5% human labels | favors 5% human labels |
|  | 5% human labels vs B0+M5 | APLS | superiority | 3 vs 3 | 0.010 vs 0.005 | 0.056 [0.034, 0.078] | 8.49 | 2.8 | .009 | Holm | favors 5% human labels | favors 5% human labels |
|  | 10% human labels vs B0+M5 | IoU | superiority | 3 vs 3 | 0.003 vs 0.005 | 0.092 [0.082, 0.102] | 26.44 | 3.5 | < .001 | Holm | favors 10% human labels | favors 10% human labels |
|  | 10% human labels vs B0+M5 | APLS | superiority | 3 vs 3 | 0.006 vs 0.005 | 0.060 [0.047, 0.072] | 13.65 | 3.8 | < .001 | Holm | favors 10% human labels | favors 10% human labels |
<!-- /table -->

Table E4. Run-level tests of E-A7.

<!-- table: e_a7: seed-level tests -->
| Hypothesis | Comparison | Metric | Check | Runs | SD of runs | Mean difference [95% CI] | t | df | p | Family | Result | Chip-level result |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
|  | Human labels vs B0 | IoU | superiority | 3 vs 3 | 0.003 vs 0.004 | 0.166 [0.157, 0.175] | 56.93 | 3.3 | < .001 | Holm | favors Human labels | favors Human labels |
|  | Human labels vs B0 | APLS | superiority | 3 vs 3 | 0.002 vs 0.006 | 0.200 [0.186, 0.214] | 54.80 | 2.3 | < .001 | Holm | favors Human labels | favors Human labels |
|  | Human labels vs B0+M5 | IoU | superiority | 3 vs 3 | 0.003 vs 0.005 | 0.154 [0.144, 0.164] | 47.48 | 3.3 | < .001 | Holm | favors Human labels | favors Human labels |
|  | Human labels vs B0+M5 | APLS | superiority | 3 vs 3 | 0.002 vs 0.005 | 0.168 [0.157, 0.178] | 57.85 | 2.5 | < .001 | Holm | favors Human labels | favors Human labels |
|  | Human labels vs 10% human labels | IoU | superiority | 3 vs 3 | 0.003 vs 0.003 | 0.062 [0.055, 0.069] | 26.02 | 4.0 | < .001 | Holm | favors Human labels | favors Human labels |
|  | Human labels vs 10% human labels | APLS | superiority | 3 vs 3 | 0.002 vs 0.006 | 0.108 [0.095, 0.122] | 30.52 | 2.3 | < .001 | Holm | favors Human labels | favors Human labels |
<!-- /table -->

Table E5. Run-level tests of E-B1, E-B2, and E-B4 on T2.

<!-- table: e_b: seed-level tests -->
| Hypothesis | Comparison | Metric | Check | Runs | SD of runs | Mean difference [95% CI] | t | df | p | Family | Result | Chip-level result |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| H3a | R layered vs R flat | mIoU | noninferiority (0.02) | 3 vs 3 | 0.034 vs 0.003 | 0.271 [0.186, 0.355] | 13.57 | 2.0 |  | Holm | non-inferior | non-inferior |
| H3a | SR layered vs SR flat | mIoU | noninferiority (0.02) | 3 vs 3 | 0.066 vs 0.013 | 0.281 [0.125, 0.436] | 7.27 | 2.2 |  | Holm | non-inferior | non-inferior |
| H3b | SR layered vs R layered | mIoU | superiority | 3 vs 3 | 0.066 vs 0.034 | 0.020 [-0.115, 0.156] | 0.47 | 3.0 | 1.000 | Holm | n.s. | favors SR layered |
| H3c | R layered vs R layered 30 cm | Line F1 (3 px) | superiority | 3 vs 3 | 0.032 vs 0.017 | -0.008 [-0.073, 0.057] | -0.38 | 3.1 | 1.000 | Holm | n.s. | favors R layered |
| H3c | R layered vs R layered 30 cm | Line F1 (3 px) | margin (0.1) | 3 vs 3 | 0.032 vs 0.017 | -0.008 [-0.073, 0.057] | -0.38 | 3.1 |  | Holm | not shown | not shown |
| H3a | R layered vs R flat | mIoU | superiority | 3 vs 3 | 0.034 vs 0.003 | 0.271 [0.186, 0.355] | 13.57 | 2.0 | .005 | exploratory | favors R layered | favors R layered |
| H3a | SR layered vs SR flat | mIoU | superiority | 3 vs 3 | 0.066 vs 0.013 | 0.281 [0.125, 0.436] | 7.27 | 2.2 | .015 | exploratory | favors SR layered | favors SR layered |
| H3b | SR layered vs R layered | mIoU over labeled layers | superiority | 3 vs 3 | 0.061 vs 0.029 | -0.006 [-0.135, 0.122] | -0.16 | 2.8 | .880 | exploratory | n.s. | favors R layered |
|  | S layered vs R layered | mIoU | superiority | 3 vs 3 | 0.011 vs 0.034 | -0.295 [-0.371, -0.218] | -14.09 | 2.4 | .002 | exploratory | favors R layered | favors R layered |
|  | M layered vs R layered | mIoU | superiority | 3 vs 3 | 0.125 vs 0.034 | -0.093 [-0.377, 0.191] | -1.24 | 2.3 | .325 | exploratory | n.s. | favors R layered |
|  | SR layered vs M layered | mIoU | superiority | 3 vs 3 | 0.066 vs 0.125 | 0.113 [-0.145, 0.371] | 1.39 | 3.0 | .258 | exploratory | n.s. | favors SR layered |
|  | R layered vs R layered 15 cm | Line F1 (3 px) | superiority | 3 vs 3 | 0.044 vs 0.184 | -0.105 [-0.531, 0.321] | -0.96 | 2.2 | .428 | exploratory | n.s. | n.s. |
|  | R layered 15 cm vs R layered 30 cm | Line F1 (3 px) | superiority | 3 vs 3 | 0.104 vs 0.026 | 0.061 [-0.181, 0.302] | 0.98 | 2.2 | .421 | exploratory | n.s. | favors R layered 15 cm |
|  | R layered vs R layered 30 cm | Line F1 (1 px) | superiority | 3 vs 3 | 0.031 vs 0.010 | 0.016 [-0.053, 0.084] | 0.84 | 2.5 | .476 | exploratory | n.s. | favors R layered |
<!-- /table -->

Table E6. Run-level tests of the post-hoc control of H3a on T2.

<!-- table: e_b1p: seed-level tests -->
| Hypothesis | Comparison | Metric | Check | Runs | SD of runs | Mean difference [95% CI] | t | df | p | Family | Result | Chip-level result |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
|  | R layered vs R flat partial | mIoU | superiority | 3 vs 3 | 0.034 vs 0.051 | 0.091 [-0.014, 0.196] | 2.56 | 3.5 | .071 | exploratory | n.s. | favors R layered |
|  | R layered vs R flat partial | mIoU over labeled layers | superiority | 3 vs 3 | 0.029 vs 0.023 | 0.002 [-0.058, 0.062] | 0.10 | 3.8 | .926 | exploratory | n.s. | n.s. |
|  | SR layered vs SR flat partial | mIoU | superiority | 3 vs 3 | 0.066 vs 0.060 | 0.077 [-0.066, 0.219] | 1.50 | 4.0 | .209 | exploratory | n.s. | favors SR layered |
|  | SR layered vs SR flat partial | mIoU over labeled layers | superiority | 3 vs 3 | 0.061 vs 0.012 | 0.000 [-0.146, 0.146] | 0.00 | 2.1 | .998 | exploratory | n.s. | n.s. |
|  | R flat partial vs R flat | mIoU | superiority | 3 vs 3 | 0.051 vs 0.003 | 0.179 [0.052, 0.306] | 6.05 | 2.0 | .026 | exploratory | favors R flat partial | favors R flat partial |
|  | R flat partial vs R flat | mIoU over labeled layers | superiority | 3 vs 3 | 0.023 vs 0.021 | 0.271 [0.221, 0.321] | 15.13 | 4.0 | < .001 | exploratory | favors R flat partial | favors R flat partial |
|  | SR flat partial vs SR flat | mIoU | superiority | 3 vs 3 | 0.060 vs 0.013 | 0.204 [0.064, 0.344] | 5.78 | 2.2 | .023 | exploratory | favors SR flat partial | favors SR flat partial |
|  | SR flat partial vs SR flat | mIoU over labeled layers | superiority | 3 vs 3 | 0.012 vs 0.003 | 0.243 [0.215, 0.270] | 34.64 | 2.3 | < .001 | exploratory | favors SR flat partial | favors SR flat partial |
<!-- /table -->
