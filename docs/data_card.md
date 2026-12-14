# Data card

This card lists every dataset, its license, and its role, and it describes the derived Track A tables. Phase 1 data live under `ORX_DATA_DIR` (default `data/`), which is not committed. SHA-256 manifests and derived tables are committed in `results/data/`.

## Licenses

| Dataset | Role | License | Redistribution | Status |
|---|---|---|---|---|
| SpaceNet 3 roads: Vegas, Paris, Shanghai, Khartoum | Track A imagery; human labels for validation and test | CC BY-SA 4.0, stated at https://spacenet.ai/spacenet-roads-dataset/ | Derived label rasters share alike | Downloaded |
| SpaceNet 5 roads: Moscow, Mumbai | Additional training geography; out-of-distribution test | CC BY-SA 4.0, stated at https://spacenet.ai/sn5-challenge/ | Derived label rasters share alike | Downloaded |
| OpenStreetMap (OSM), two Overpass attic snapshots | Training labels | ODbL 1.0 (https://www.openstreetmap.org/copyright) | Derived databases stay ODbL; attribution "© OpenStreetMap contributors" | Downloaded |
| DeepGlobe roads (Kaggle mirror `balraj98/deepglobe-road-extraction-dataset`) | Training data for the DeepGlobe baseline | DigitalGlobe Internal Use License and Facebook Annotation License; both expired on 2019-07-31 | No redistribution | Downloaded; used by the user's decision of 2026-12-05; section "DeepGlobe roads" |
| Massachusetts roads (Mnih, 2013), test split | Out-of-distribution test | No license stated at https://www.cs.toronto.edu/~vmnih/data/; the page asks for a citation of the thesis | No redistribution | Downloaded |
| PDOK aerial orthophoto RGB 2026, 8 cm (WMS layer `2026_orthoHR`) | Track B imagery | CC BY 4.0, attribution "Beeldmateriaal Nederland" | With attribution | Downloaded; section "Track B: Netherlands" |
| SWISSIMAGE 10 cm (swisstopo), 2025 flight, 20 windows of the Winterthur area | Swiss tiles of the gold test set | swisstopo terms of use for free geodata (OGD): free use including commercial use; the source is mandatory | With attribution "© swisstopo" | Downloaded; section "Gold test set T1" |
| BGT (Basisregistratie Grootschalige Topografie), PDOK OGC API, seven collections | Surface labels (L0); paved and Rijkswaterstaat masks | CC0 1.0 | Yes | Downloaded |
| Rijkswaterstaat Geografische Areaalregistratie (GDR), road markings | Marking labels (L1 to L4) | CC0 1.0 | Yes | Downloaded |
| DLR SkyScapes | Lane-marking benchmark | Non-commercial; registration | No redistribution | Not downloaded; needs the user's registration |
| Argoverse 2 HD maps (optional) | Marking types, drivable areas, crosswalks | CC BY-NC-SA 4.0 | Non-commercial | Not downloaded (optional) |
| Synthetic layered scenes | Track B pretraining | Apache-2.0 (this project); backgrounds are PDOK windows under CC BY 4.0 | With the PDOK attribution | Generated; section "Track B: Netherlands" |
| Gold test set T1 | Exploratory Track B test on municipal and Swiss roads | CC BY 4.0 (this project); images keep their source terms | Yes, with the image attributions | Tiles selected; annotation by the user; section "Gold test set T1" |
| OSM, current Overpass extracts of every way with a `highway` tag around the T1 tiles of each country and around the export block group | E-B6: the netconvert baseline, the stations, and the segments of the OpenDRIVE export | ODbL 1.0 (https://www.openstreetmap.org/copyright) | Derived databases, including the SUMO and OpenDRIVE networks, stay ODbL; attribution "© OpenStreetMap contributors" | Downloaded by `orx ablate --matrix e_b6 --stage lanes` and `--stage export` |

Overture transportation segments are not used. Section "OSM snapshots" gives the reason.

## SpaceNet chips

The public bucket `spacenet-dataset` was listed over HTTPS on 2026-12-05. `orx data spacenet` downloads the PS-RGB chips and the `geojson_roads_speed` labels. `results/data/manifest_spacenet.csv` holds the size, ETag, and SHA-256 of every file. It lists 10,071 files with 40.31 GB, including one `road_speed_estimates.txt` per SpaceNet 3 city. Each SpaceNet city forms one area of interest (AOI).

| AOI | Challenge | PS-RGB chips | Chips with human labels | Pixel type | Imagery date | Date source |
|---|---|---|---|---|---|---|
| Vegas | SN3 | 989 | 981 | uint16 | 2015-10-22 | Van Etten et al. (2018), Table 1 |
| Paris | SN3 | 310 | 257 | uint16 | 2016-02-29 | Van Etten et al. (2018), Table 1 |
| Shanghai | SN3 | 1,198 | 1,028 | uint16 | 2015-06-06 | Van Etten et al. (2018), Table 1 |
| Khartoum | SN3 | 283 | 283 | uint16 | 2015-04-13 | Van Etten et al. (2018), Table 1 |
| Moscow | SN5 | 1,353 | 1,353 | uint8 | 2018-02-13 | https://www.spacenet.ai/moscow/ (catalog ID 1040010038B6B100) |
| Mumbai | SN5 | 1,016 | 1,016 | uint8 | 2018-01-06 | https://www.spacenet.ai/mumbai/ (catalog ID 1040010036125500) |
| Total | | 5,149 | 4,918 | | | |

SpaceNet 3 reuses the SpaceNet 2 WorldView-3 imagery in 400 m chips, so the SpaceNet 2 acquisition dates apply (Van Etten et al., 2018, arXiv:1807.01232). SpaceNet 3 has 231 chips with imagery but no label file in `geojson_roads_speed` or in `geojson_roads`. These chips can serve OSM-supervised training and never enter validation or test.

All chips are 1300 x 1300 px in EPSG:4326 with equal spacing in degrees on both axes. The spacing is 2.7e-6 degrees for the four SpaceNet 3 AOIs, 3.1116e-6 degrees for Moscow, and 2.8104e-6 degrees for Mumbai. A pixel therefore spans fewer metres east to west than north to south, by the cosine of the latitude.

## Images and labels

`orx labels` warps each chip to the Universal Transverse Mercator (UTM) zone of its AOI at 0.6 m. Grid origins lie on multiples of 0.6 m. Each band is stretched linearly from its 2nd to its 98th percentile on valid pixels and stored as 8-bit. The 8-bit SpaceNet 5 chips receive the same stretch. Pixel value 0 in all bands marks missing imagery. The chip sizes after warping differ by AOI.

<!-- table: Sizes -->
| AOI | Width (px) | Height (px) |
|---|---|---|
| Vegas | 538 to 540 | 659 to 661 |
| Paris | 434 to 436 | 655 to 656 |
| Shanghai | 564 to 567 | 655 to 657 |
| Khartoum | 629 to 630 | 649 to 650 |
| Moscow | 437 to 441 | 758 to 760 |
| Mumbai | 650 to 652 | 682 to 684 |
<!-- /table -->

Paris and Moscow chips are narrower than the 512 px training crop. The training loader pads them with image value 0 and label 255, so the padding never enters the loss.

Every label raster is uint8 with 1 for road, 0 for background, and 255 for ignore. Pixels without imagery are 255 in every label set.

| Label set | Lines | Road width | Ignore band | Role |
|---|---|---|---|---|
| `human_fixed` | SpaceNet centerlines | 3.0 m | none | Validation and test labels |
| `human_w12` | SpaceNet centerlines | 12.0 m | none | Test labels of the exploratory E-A1 re-analysis, at the width of Singh et al. (2018) |
| `osm_now_fixed` | OSM at 2026-12-05 | 3.0 m | none | Training label of the reproduction |
| `osm_date_fixed` | OSM at the imagery date | 3.0 m | none | Date-matched label (M4) |
| `osm_now_noise` | OSM at 2026-12-05 | class aware | out to twice the half width | Noise-aware target (M3) |
| `osm_date_noise` | OSM at the imagery date | class aware | out to twice the half width | M3 combined with M4 |

The class-aware width takes a `width` tag between 2 and 40 m first. Otherwise it multiplies the `lanes` tag by the lane width, which is 3.5 m for motorway and trunk roads with their links and 3.0 m for all other classes. Without a `lanes` tag, motorway to residential roads count as two lanes, and living streets, service roads, and links count as one lane. The result is clipped to 2 to 40 m. Labels use the classes motorway, trunk, primary, secondary, tertiary, unclassified, residential, living_street, service, and the five link classes. The Overpass query also returns `track` and `road` ways, and the labels exclude them.

## Filters and splits

Two filters decide which chips enter training and evaluation. Every use requires a valid imagery fraction of at least 0.25. OSM-supervised training also requires at least 25 distinct OSM ways of the 2026-12-05 snapshot in the zoom 15 tile of the chip centroid. Validation and test chips skip the tile filter, so evaluation also covers poorly mapped areas.

The block split groups chips by the zoom 15 tile of their centroid. Within each AOI, the tiles are ordered by the SHA-256 hash of `seed/aoi/x/y` with seed 0. Whole tiles go to train, validation, and test in the proportions 70%, 10%, and 20% of chips. The leave-one-city-out schemes `loco_<aoi>` hold out all chips of one AOI as test. Chips without human labels never enter validation or test. `results/data/chips.csv` holds the split and both filter flags per chip, and `results/data/chip_counts.csv` holds the counts below.

<!-- table: Chip counts -->
| AOI | Train chips | Val chips | Test chips | Train, usable for OSM training | Val, usable for evaluation | Test, usable for evaluation |
|---|---|---|---|---|---|---|
| Vegas | 691 | 101 | 197 | 659 | 99 | 187 |
| Paris | 215 | 34 | 61 | 117 | 25 | 48 |
| Shanghai | 837 | 121 | 240 | 550 | 92 | 213 |
| Khartoum | 198 | 29 | 56 | 173 | 25 | 50 |
| Moscow | 948 | 133 | 272 | 843 | 133 | 272 |
| Mumbai | 708 | 109 | 199 | 453 | 109 | 197 |
| Total | 3,597 | 527 | 1,025 | 2,795 | 483 | 967 |
<!-- /table -->

Training chips need both filters. Evaluation chips need valid imagery and human labels. Of the 3,597 training chips, 2,795 (77.7%) pass both filters.

<!-- table: Filters -->
| AOI | Chips | With human labels | Valid fraction ≥ 0.25 | Tile filter |
|---|---|---|---|---|
| Vegas | 989 | 981 | 947 | 989 |
| Paris | 310 | 257 | 275 | 196 |
| Shanghai | 1,198 | 1,028 | 1,115 | 856 |
| Khartoum | 283 | 283 | 248 | 281 |
| Moscow | 1,353 | 1,353 | 1,353 | 1,214 |
| Mumbai | 1,016 | 1,016 | 1,002 | 681 |
| Total | 5,149 | 4,918 | 4,940 | 4,217 |
<!-- /table -->

The tile filter fails for 114 Paris chips (36.8%), 342 Shanghai chips (28.5%), 335 Mumbai chips (33.0%), 139 Moscow chips (10.3%), and 2 Khartoum chips. It passes every Vegas chip.

The valid fraction is the share of chip pixels with imagery after warping.

<!-- table: Valid fraction -->
| AOI | Processed chips | Mean | Median | Below 0.25 | Below 0.6 | Below 0.01 |
|---|---|---|---|---|---|---|
| Vegas | 989 | 0.907 | 0.960 | 42 | 64 | 1 |
| Paris | 310 | 0.823 | 0.975 | 35 | 58 | 3 |
| Shanghai | 1,198 | 0.875 | 0.973 | 83 | 132 | 32 |
| Khartoum | 283 | 0.731 | 0.900 | 35 | 81 | 3 |
| Moscow | 1,353 | 0.941 | 0.955 | 0 | 7 | 0 |
| Mumbai | 1,016 | 0.932 | 0.973 | 14 | 67 | 0 |
| All | 5,149 | 0.899 | 0.961 | 209 | 409 | 39 |
<!-- /table -->

In total, 209 of 5,149 chips (4.1%) fall below the 0.25 threshold, and 39 of them hold less than 1% valid imagery.

## OSM snapshots

`orx data osm` sends one Overpass query per 0.05 degree grid cell for road ways with inline geometry. A cell that exceeds the server's memory or time limit splits into four, up to three times. Each AOI gets two attic snapshots, one at its imagery date and one at 2026-12-05. The query area covers the zoom 15 tiles that touch the chips plus a margin of 0.002 degrees. Both snapshots come from the VK Maps Overpass instance `https://maps.mail.ru/osm/tools/overpass/api`. Its database timestamps (`timestamp_osm_base`) lie between 2026-12-05T15:32:36Z and 2026-12-05T17:28:35Z. `results/data/osm_snapshots.csv` records the query, server, timestamps, way counts, and SHA-256 of each snapshot file.

<!-- table: OSM snapshots -->
| AOI | Imagery date | Query area (km²) | Ways at imagery date | Ways at current date | Ratio |
|---|---|---|---|---|---|
| Vegas | 2015-10-22 | 232.4 | 11,699 | 40,549 | 3.47 |
| Paris | 2016-02-29 | 78.7 | 5,940 | 12,227 | 2.06 |
| Shanghai | 2015-06-06 | 345.3 | 2,016 | 10,226 | 5.07 |
| Khartoum | 2015-04-13 | 145.1 | 6,106 | 14,640 | 2.40 |
| Moscow | 2018-02-13 | 184.3 | 17,964 | 29,582 | 1.65 |
| Mumbai | 2018-01-06 | 205.7 | 5,211 | 19,209 | 3.69 |
| Total |  | 1,191.6 | 48,936 | 126,433 | 2.58 |
<!-- /table -->

The ratio column divides the ways at the current date (2026-12-05) by the ways at the imagery date.

Overture transportation segments are not used. With two Overpass snapshots, both label dates share one query, one tag schema, and the same way identifiers, so M4 changes the label date alone. Overture segments also lack the `lanes` tag that the class-aware widths need.

OSM data are © OpenStreetMap contributors and available under the Open Database License (ODbL) 1.0. The snapshot files and the OSM label rasters are derivative databases and remain ODbL.

## Label noise

The noise table compares OSM with the SpaceNet human centerlines on the training chips of the block split. All lines are clipped to the valid imagery and sampled every 1 m. Omission is the share of human length farther than 3 m from OSM. Commission is the share of OSM length farther than 3 m from human lines. Added is the share of current OSM length farther than 3 m from date-matched OSM, and removed is the share of date-matched OSM length farther than 3 m from current OSM. `orx split` writes the table to `results/data/noise_osm_vs_human.csv`.

<!-- table: Noise -->
| AOI | Train chips | Human (km) | OSM date (km) | Omission date | Commission date | OSM current (km) | Omission current | Commission current | Added | Removed |
|---|---|---|---|---|---|---|---|---|---|---|
| Vegas | 685 | 1,578.2 | 980.1 | 52.1% | 23.7% | 1,718.8 | 13.4% | 20.1% | 50.0% | 13.3% |
| Paris | 180 | 182.5 | 168.9 | 39.1% | 34.1% | 215.7 | 34.9% | 44.0% | 27.4% | 8.5% |
| Shanghai | 717 | 1,453.8 | 365.6 | 84.7% | 40.3% | 753.0 | 74.0% | 50.4% | 61.0% | 20.4% |
| Khartoum | 198 | 441.2 | 258.0 | 58.9% | 31.2% | 411.6 | 42.7% | 39.1% | 57.1% | 32.1% |
| Moscow | 948 | 1,614.1 | 1,469.5 | 68.0% | 64.8% | 1,870.6 | 61.4% | 66.3% | 32.5% | 14.8% |
| Mumbai | 708 | 922.4 | 786.4 | 57.3% | 49.5% | 1,293.7 | 53.0% | 65.7% | 55.4% | 28.0% |
| All | 3,436 | 6,192.1 | 4,028.5 | 64.8% | 46.1% | 6,263.4 | 48.8% | 49.0% | 46.9% | 18.3% |
<!-- /table -->

Against current OSM, omission ranges from 13.4% in Vegas to 74.0% in Shanghai, and commission ranges from 20.1% in Vegas to 66.3% in Moscow. Date-matched OSM has higher omission than current OSM in all six AOIs. Its commission is lower in five AOIs and higher in Vegas (23.7% against 20.1%). Pooled over all AOIs, omission is 64.8% for date-matched OSM and 48.8% for current OSM. Pooled commission is 46.1% and 49.0%.

The next table splits omission and commission by the distance to the other source. In the 3 to 10 m class, the nearest line of the other source lies 3 to 10 m away. In the class beyond 10 m, the other source has no line within 10 m.

<!-- table: Distance classes -->
| AOI | Omission date, 3 to 10 m | Omission date, beyond 10 m | Omission current, 3 to 10 m | Omission current, beyond 10 m | Commission date, 3 to 10 m | Commission date, beyond 10 m | Commission current, 3 to 10 m | Commission current, beyond 10 m |
|---|---|---|---|---|---|---|---|---|
| Vegas | 17.8% | 34.3% | 10.4% | 3.0% | 22.5% | 1.2% | 11.3% | 8.8% |
| Paris | 23.4% | 15.8% | 25.8% | 9.2% | 25.7% | 8.4% | 25.0% | 19.0% |
| Shanghai | 11.3% | 73.4% | 23.2% | 50.8% | 35.5% | 4.8% | 40.2% | 10.2% |
| Khartoum | 18.8% | 40.1% | 26.8% | 15.9% | 27.7% | 3.5% | 27.8% | 11.3% |
| Moscow | 41.2% | 26.8% | 43.0% | 18.4% | 47.2% | 17.6% | 41.2% | 25.2% |
| Mumbai | 35.4% | 21.8% | 42.9% | 10.2% | 37.5% | 11.9% | 36.6% | 29.1% |
| All | 25.2% | 39.5% | 28.4% | 20.4% | 36.1% | 10.1% | 30.5% | 18.6% |
<!-- /table -->

For date-matched OSM, most pooled omission lies beyond 10 m (39.5% of human length). Against current OSM, this class falls to 20.4%. Shanghai has the largest share beyond 10 m, with 50.8% of human length against current OSM. In Moscow and Mumbai, the 3 to 10 m class holds 43.0% and 42.9% of human length against current OSM.

The offset is the median distance from human samples to the nearest OSM line, over samples within 10 m. The shift is the median east and north component of the vector from each of these samples to the nearest OSM point. A georegistration error between imagery and OSM appears as a shift.

<!-- table: Offsets -->
| AOI | Offset date (m) | Shift east date (m) | Shift north date (m) | Offset current (m) | Shift east current (m) | Shift north current (m) |
|---|---|---|---|---|---|---|
| Vegas | 1.67 | +0.06 | +0.04 | 1.09 | +0.01 | +0.03 |
| Paris | 1.72 | +0.67 | +0.40 | 1.75 | +0.73 | +0.54 |
| Shanghai | 2.51 | -0.33 | +0.35 | 2.83 | -0.47 | +0.79 |
| Khartoum | 1.93 | +0.00 | +0.22 | 1.91 | +0.00 | +0.42 |
| Moscow | 3.44 | +0.97 | +0.64 | 3.17 | +0.74 | +0.74 |
| Mumbai | 2.68 | +0.76 | -0.06 | 2.85 | +1.00 | -0.06 |
<!-- /table -->

Every median shift component lies between -0.47 and +1.00 m, so no component exceeds two pixels at 0.6 m.

Per-chip medians reveal local misregistration that cancels out in the AOI medians. `results/data/noise_per_chip.csv` holds the matched samples, offset, and shift of every training chip for both snapshots. The table summarizes the length of the per-chip median shift against current OSM for chips with at least 50 matched samples.

<!-- table: Chip shifts -->
| AOI | Chips | 25th pct (m) | Median (m) | 75th pct (m) | 90th pct (m) | Above 2 m |
|---|---|---|---|---|---|---|
| Vegas | 677 | 0.03 | 0.10 | 0.38 | 0.85 | 1.3% |
| Paris | 151 | 0.68 | 1.25 | 2.36 | 3.58 | 33.8% |
| Shanghai | 667 | 0.78 | 1.51 | 2.67 | 3.96 | 39.9% |
| Khartoum | 188 | 0.34 | 0.68 | 1.33 | 2.18 | 11.7% |
| Moscow | 887 | 0.92 | 1.52 | 2.39 | 3.44 | 35.1% |
| Mumbai | 415 | 0.69 | 1.22 | 2.04 | 3.02 | 26.7% |
<!-- /table -->

Vegas chips have a median shift of 0.10 m, and 1.3% of them exceed 2 m. In Paris, Shanghai, Moscow, and Mumbai, 26.7% to 39.9% of chips exceed 2 m. Vegas also has the lowest omission and commission against current OSM. Whether current OSM in Vegas shares a source with the SpaceNet labels is open (open issue 5 in `docs/progress.md`).

The class table splits the commission of current OSM by the class group of each OSM way. Motorway and trunk include their links. Primary to tertiary includes their links. Residential includes unclassified roads and living streets. `results/data/noise_by_class.csv` holds both snapshots.

<!-- table: Commission by class -->
| AOI | Class group | Share of OSM length | Commission, 3 to 10 m | Commission, beyond 10 m |
|---|---|---|---|---|
| Vegas | motorway and trunk | 3.2% | 22.4% | 2.4% |
| Vegas | primary to tertiary | 19.7% | 15.8% | 1.2% |
| Vegas | residential | 37.3% | 11.2% | 3.7% |
| Vegas | service | 39.8% | 8.2% | 18.0% |
| Paris | motorway and trunk | 2.1% | 21.1% | 4.1% |
| Paris | primary to tertiary | 17.8% | 34.8% | 1.7% |
| Paris | residential | 46.3% | 25.8% | 5.8% |
| Paris | service | 33.9% | 19.0% | 47.1% |
| Shanghai | motorway and trunk | 9.5% | 30.8% | 6.8% |
| Shanghai | primary to tertiary | 27.6% | 38.3% | 9.1% |
| Shanghai | residential | 37.6% | 45.7% | 5.6% |
| Shanghai | service | 25.4% | 37.7% | 19.5% |
| Khartoum | motorway and trunk | 4.1% | 36.8% | 0.0% |
| Khartoum | primary to tertiary | 16.2% | 32.1% | 1.9% |
| Khartoum | residential | 71.1% | 25.8% | 12.3% |
| Khartoum | service | 8.6% | 31.9% | 27.0% |
| Moscow | motorway and trunk | 0.1% | 35.4% | 0.0% |
| Moscow | primary to tertiary | 25.8% | 45.0% | 16.1% |
| Moscow | residential | 9.7% | 51.3% | 11.3% |
| Moscow | service | 64.4% | 38.1% | 30.9% |
| Mumbai | motorway and trunk | 8.5% | 27.9% | 31.4% |
| Mumbai | primary to tertiary | 27.0% | 47.3% | 3.8% |
| Mumbai | residential | 42.3% | 36.5% | 33.6% |
| Mumbai | service | 22.2% | 27.2% | 50.3% |
<!-- /table -->

Service ways form 64.4% of current OSM length in Moscow, 39.8% in Vegas, and 8.6% in Khartoum. In every AOI, service ways have the largest commission beyond 10 m, from 18.0% in Vegas to 50.3% in Mumbai. In Moscow, the 3 to 10 m commission lies between 38.1% and 51.3% in each of the three class groups with more than 5% of the OSM length.

A divided road can appear in OSM as two one-way ways, one per carriageway, and in the human labels as one centerline between them. Such roads raise the 3 to 10 m share of human samples whose nearest way is one-way. The next table gives, for human samples with current OSM within 10 m, the share at 3 to 10 m by the `oneway` tag of the nearest way.

<!-- table: Nearest way -->
| AOI | Matched length with a one-way nearest way | 3 to 10 m, one-way nearest way | 3 to 10 m, two-way nearest way |
|---|---|---|---|
| Vegas | 20.5% | 13.2% | 10.2% |
| Paris | 32.6% | 30.8% | 27.2% |
| Shanghai | 27.2% | 40.7% | 49.5% |
| Khartoum | 15.7% | 35.0% | 31.2% |
| Moscow | 20.2% | 48.3% | 53.8% |
| Mumbai | 43.0% | 43.6% | 50.8% |
<!-- /table -->

In Moscow, 48.3% of the matched human length nearest to a one-way OSM way lies at 3 to 10 m, against 53.8% for a two-way OSM way. Mumbai shows 43.6% against 50.8%. Divided roads therefore do not explain the 3 to 10 m class in these two AOIs.

## QA mosaic

`results/data/qa_mosaic.jpg` shows 24 chips, four per AOI. They are drawn with seed 0 from the chips with human labels and a valid fraction of at least 0.25. Human labels are yellow, and current OSM labels are blue. In the chips with roads, both label sources follow visible roads. In Moscow chips 920 and 1074, current OSM has lines around buildings without human lines, and several OSM lines run parallel to human lines without overlapping them. In Shanghai chip img50, human lines follow unpaved tracks without current OSM lines. Some chips show mostly water, forest, or missing imagery and hold few or no lines.

## Massachusetts roads

`orx data massachusetts` downloads the 49 test images and maps from https://www.cs.toronto.edu/~vmnih/data/ (98 files, 0.44 GB). `results/data/manifest_massachusetts.csv` holds their sizes and SHA-256 hashes. The images have a ground sampling distance (GSD) of 1.0 m. They are resampled to 0.6 m (2500 x 2500 px), bilinearly for images and by nearest neighbour for maps. Map pixels of at least 128 are road. All-white image regions of at least 10,000 px at 1.0 m are ignore pixels, and they cover at most 1.7% of a test image (mean 0.04%). Road labels are 5 to 7 px wide at 1 m (5th percentile 5.0, median 5.3, 95th percentile 7.0 px), and the fixed OSM labels are 3 m wide. Pixel metrics on Massachusetts therefore depend on the label width (open issue 1 in `docs/progress.md`).

## DeepGlobe roads

The Kaggle mirror `balraj98/deepglobe-road-extraction-dataset` (version 2, 4.12 GB) gives its license as "Other (specified in description)". The description names three governing documents: the DeepGlobe Rules (version 3.2), the DigitalGlobe Internal Use License Agreement, and the Facebook Annotation License Agreement. All three were read from http://deepglobe.org/docs/ on 2026-12-05. The HTTPS address of that site fails, because its certificate covers only GitHub domains.

Both license agreements expired on 2019-07-31. On expiration, the DigitalGlobe agreement requires the licensee to stop using the imagery and its derivatives, to delete them permanently, and to certify the deletion in writing within ten days (Section 11). It limits use to internal business purposes, and its definition of a commercial purpose includes use in any book, news publication, or journal (Section 13). It places features extracted from the imagery under the same use restrictions (Section 6). The Annotation License limits the road masks to internal use with the imagery and the competition (Section 1). No document mentions trained models. The DeepGlobe Rules leave the data terms to the two license agreements.

A download with the user's Kaggle token started on 2026-12-05 and was stopped at 690 MB of 3.79 GB after this check. On 2026-12-05 the user decided to use DeepGlobe despite the expired agreements, and the download was restarted. The data and its derivatives stay internal and are never redistributed. Weights trained on DeepGlobe are never released. Figures show no DeepGlobe imagery or masks, and reports give DeepGlobe results as metrics only.

`orx data deepglobe` downloaded version 2 of the mirror. `results/data/manifest_deepglobe.csv` lists 14,798 files with 4.12 GB and their SHA-256 hashes: 6,226 train images with masks, 1,243 validation images, 1,101 test images, `class_dict.csv`, and `metadata.csv`. The validation and test images have no masks. The train tiles measure 1024 x 1024 px at a GSD of 0.5 m and carry no georeference. Mask pixels of at least 128 are road. The tiles are resampled to 0.6 m (853 x 853 px), bilinearly for images and by nearest neighbour for masks.

## Track B: Netherlands

`orx data nl` downloads three regions of the Dutch national grid (EPSG:28992). Each region is a square of 30 x 30 blocks. A block is 1,920 px at 8 cm, which is 153.6 m. Imagery comes from the PDOK WMS as JPEG tiles of the 2026 orthophoto (flights from mid-February to mid-April 2026). BGT objects are the versions valid on 2026-03-15. GDR markings come from the Rijkswaterstaat MapServer, because its WFS and OGC API endpoints failed with a database pool error on 2026-12-07. `sha256.csv` under the data root lists every file.

| Region | Kind | Center (x, y) in m | Role | Blocks | Kept | Train | Val | Test |
|---|---|---|---|---|---|---|---|---|
| Rotterdam | urban | (90536, 438036) | training | 900 | 831 | 747 | 84 | 0 |
| Hattemerbroek (A28 and A50) | rural | (197433, 499298) | training | 900 | 516 | 457 | 59 | 0 |
| Zoetermeer | suburban | (93536, 452336) | held-out test | 900 | 800 | 0 | 0 | 800 |
| Total | | | | 2,700 | 2,147 | 1,204 | 143 | 800 |

A block is kept when at least 1% of its pixels are carriageway. Validation takes 10% of the 3 x 3 block groups of each training region by a seeded hash.

### Layer labels

`orx labels --dataset nl` writes a five-band label raster per block (`orx.data.nl_labels`). Each band holds 0, 1, or 255 (no label).

1. L0 surface: BGT `wegdeel` objects with a carriageway function (local, regional, motorway, and expressway carriageway, public transport lane, level crossing, and woonerf), painted by relative height so that the top object is visible. `transitie` parts carry no label.
2. L1 lane lines, L3 stop and give-way lines, and L4 arrows: GDR gives each marking a corridor of its stated width plus 0.2 m on each side. Arrows get a rectangle along their bearing. The label is the visible paint inside the corridor: the white top-hat of the image above max(Otsu threshold, 20).
3. L2 crossings: GDR crossing areas for pedestrians and cyclists, as amodal polygons.
4. The marking layers are known off paved ground (with a 1 m margin), on BGT road parts that Rijkswaterstaat holds, and inside GDR crossing areas and marking corridors. Elsewhere on paved ground they carry no label, because GDR covers Rijkswaterstaat roads only. Paint on Rijkswaterstaat road parts that no GDR object explains (lines missing from GDR, gantries, glare) carries no label either. GDR objects without a usable type (symbols, calibration lines, objects yet to be surveyed) carry no label in a buffer around them. Inside a marking corridor, the label of the corridor's layer overrides these buffers. In the 274 blocks with GDR markings, the buffers cover 1.05% of the lane-line positives, 1.63% of the stop-line positives, and 0.44% of the arrow positives.
5. GDR fills unknown construction dates with placeholders such as 7777-01-01. Dates from 2100 on count as unknown. No marking with a known date was laid after the flights.

| Region | Split | Surface px | Line px | Crossing px | Stop px | Arrow px | Blocks with Rijkswaterstaat roads |
|---|---|---|---|---|---|---|---|
| Rotterdam | train | 354,755,503 | 1,889,411 | 200,591 | 9,266 | 81,690 | 71 |
| Rotterdam | val | 39,090,952 | 250,034 | 3,477 | 657 | 8,004 | 8 |
| Hattemerbroek | train | 129,052,071 | 2,771,282 | 23,419 | 8,661 | 54,823 | 104 |
| Hattemerbroek | val | 20,480,055 | 492,397 | 0 | 0 | 2,442 | 18 |
| Zoetermeer | test | 359,867,278 | 1,771,401 | 2,027 | 6,284 | 54,163 | 47 |

The real labels supervise markings almost only on motorways and their ramps. Crossings and stop lines are rare: the test region holds 2,027 crossing pixels and 6,284 stop-line pixels. `results/data_nl/blocks.csv` gives the counts per block.

### Shift analysis

For every block, the labelling step finds the offset within ±25 px (±2 m) that maximizes the normalized cross-correlation (NCC) between a label raster and an image response. BGT carriageway edges are matched to the gradient magnitude, and GDR markings to the white top-hat. An offset is reliable when the block has at least 2,000 label pixels, the NCC peak is at least 0.1, and the peak lies inside the search window. `results/data_nl/shifts.csv` holds the summary.

| Source | Region | Estimated | Reliable | Median offset x, y (m) | Median offset size (m) | NCC at zero | NCC gain | Deviation from neighbours (m) |
|---|---|---|---|---|---|---|---|---|
| BGT | Rotterdam | 838 | 57 | 0.00, -0.16 | 0.24 | 0.096 | 0.037 | 0.56 |
| BGT | Hattemerbroek | 551 | 105 | 0.08, -0.08 | 1.07 | 0.060 | 0.077 | 1.05 |
| BGT | Zoetermeer | 807 | 61 | 0.00, -0.16 | 0.80 | 0.078 | 0.043 | 0.81 |
| GDR | Rotterdam | 85 | 63 | -0.08, 0.00 | 0.33 | 0.241 | 0.008 | 0.57 |
| GDR | Hattemerbroek | 118 | 110 | 0.00, 0.00 | 0.25 | 0.295 | 0.006 | 0.30 |
| GDR | Zoetermeer | 46 | 42 | -0.04, 0.00 | 0.65 | 0.271 | 0.004 | 1.03 |

The median offsets of all regions lie within 0.16 m (2 px). The offsets of single blocks are not spatially coherent: each deviates from the median of its reliable neighbours by about as much as its own size. For GDR, the best offset raises the NCC by a median of 0.006 only. Long straight lines leave the offset along the road undetermined, and weak edge responses leave the BGT peaks flat. The per-block offsets therefore measure estimation noise rather than misregistration. The labels use the registered geometry without offsets (`shift.apply: false`).

### Label frequencies

`results/data_nl/frequencies.csv` gives the share of positive pixels among the labeled pixels of each layer, and the share of each flat class, over the training blocks. The pilots of `docs/preregistration.md` (Phase 5) tested median-frequency loss weights from this table. The Track B experiments use unit weights.

| Layer or class | Layer frequency | Flat class frequency |
|---|---|---|
| Background | | 0.9603 |
| Surface | 0.1090 | 0.0375 |
| Line | 0.00213 | 0.00194 |
| Crossing | 0.000102 | 0.000101 |
| Stop | 0.0000082 | 0.0000080 |
| Arrow | 0.0000623 | 0.0000623 |

The flat target takes the first positive layer in the order arrow, stop, line, crossing, surface, so the flat surface class excludes carriageway under markings. A flat pixel carries no label when its class depends on a layer without a label.

### Points for class-uniform sampling

`orx labels --dataset nl` also writes `centroids.csv` under the Track B data root. For each block and marking layer, the file holds the centroid of the positive pixels in each cell of 256 px with at least 20 such pixels. Training centers half of the real crops on these points (`orx.data.layer_dataset`). A sidecar file `centroids.json` holds the settings, the label settings, and the hash of the manifest.

| Split | Line points (blocks) | Crossing points (blocks) | Stop points (blocks) | Arrow points (blocks) |
|---|---|---|---|---|
| Train | 3,168 (187) | 75 (23) | 56 (21) | 295 (69) |
| Val | 445 (26) | 1 (1) | 2 (1) | 19 (6) |
| Test | 952 (51) | 3 (1) | 17 (7) | 96 (21) |

### Synthetic scenes

`orx synth` renders scenes of 512 px at 8 cm with exact labels for the same five layers (`orx.data.synth_layers`, `configs/synth/default.yaml`). Marking dimensions follow CROW publication 207 (2024) and the Rijkswaterstaat GDR types. The source comments list each value. Scenes are composited onto 1,980 road-free windows of 409 training blocks (`backgrounds.csv` under the Track B data root): 1,701 from Hattemerbroek and 279 from Rotterdam. A window is road-free when it holds no carriageway and no paved ground without marking labels. The gallery in `results/data_nl/figures/synth_gallery.jpg` shows 16 scenes with their layers.

Five sets of 10,000 scenes each share their seeds. `full` uses every component. `no_textures`, `no_occluders`, `no_sensor`, and `no_wear` each switch one component off (E-B3). JPEG compression belongs to the sensor model, so the `no_sensor` scenes are PNG files.

Known limits of the generator: junctions are two straight roads with rounded corners, without slip roads, roundabouts, or turn-lane tapers. Vehicles are flat top-down shapes without parallax. Tree crowns are single blobs, and building shadows are half-planes. Wear is noise based. All roads of a scene share one lane width.

## Gold test set T1

`orx gold --stage select` draws 80 tiles of 512 px at 8 cm (`results/gold/tiles.csv`). Sixty tiles are crops of the Zoetermeer test blocks. Twenty tiles are windows of SWISSIMAGE 10 cm around Winterthur from the 2025 flight, read from the cloud-optimized GeoTIFFs of the swisstopo STAC API and resampled to 8 cm by GDAL `average`. `results/gold/tiles.csv` holds the URL and the checksum of each source sheet. OSM nodes of crossings and signals and OSM roads choose the tile centers; the queries ran against the VK Maps Overpass instance on 2026-12-10. The tiles store no OSM data except node IDs.

The swisstopo terms of use for free geodata were read on 2026-12-10 at https://www.swisstopo.admin.ch/ogd-conditions (version 1.3.2021, page published on 2022-08-26). They allow use, distribution, processing, and commercial use, and they require the source reference, such as "© swisstopo". SWISSIMAGE is not among the products with a different reference. The labels follow `docs/annotation_guide.md` and the protocol in `docs/preregistration.md` (subsection "Gold test set T1: annotation protocol").
