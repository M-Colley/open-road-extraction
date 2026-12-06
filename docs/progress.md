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

GPU-hours used: 7.5 in Phase 2 and below 0.1 before.

## Phase 0: scaffold and environment (2026-12-05)

Machine: Windows 11 Pro, Intel Core i7-14700K (28 logical CPUs), 63.7 GB RAM, NVIDIA GeForce RTX 5080 (16 GB, compute capability 12.0, driver 610.88). Free disk at the start: 22.3 GB on C: (repository drive) and 1,967 GB on D:.

| Step | Command | Outcome |
|---|---|---|
| Environment | `uv sync` | Python 3.14.4, torch 2.15.0+cu132, CUDA 13.2, cuDNN 9.26, GDAL 3.12.2, PROJ 9.8.1. |
| Lint | `uv run ruff check` and `uv run ruff format --check` | Pass. |
| Benchmark | `uv run orx env --benchmark` | Table below. Files in `results/env/`. |
| Smoke test | `uv run orx smoke` | Pass on the CPU in 25.5 to 40.5 s across four runs. Test IoU 0.728 on synthetic tiles. |
| Prose check | `mechcheck check` on README and docs prose in a LaTeX wrapper | Info-level findings only. Two fixed: unexpanded CVPRW and GSD. |
| Unit tests | `uv run pytest` | All 52 tests pass in 17.5 s. The suite found one bug (smp models without `kwargs` failed to build), which is fixed. |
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

## Phase 1: Track A data (2026-12-05)

Data and runs live on D: (`ORX_DATA_DIR=D:/orx/data`, `ORX_RUNS_DIR=D:/orx/runs`). Logs are in `D:/orx/logs/`.

| Step | Command | Outcome |
|---|---|---|
| SpaceNet listing | `orx data spacenet` (listing step) | 5,149 PS-RGB chips and 4,918 label files in six AOIs. 231 SpaceNet 3 chips (Vegas 8, Paris 53, Shanghai 170) have no label file in `geojson_roads_speed` or `geojson_roads`. |
| SpaceNet download | `orx data spacenet --workers 6` | Done. The manifest `results/data/manifest_spacenet.csv` lists 10,071 files with 40.31 GB: 5,149 PS-RGB chips, 4,918 GeoJSON label files, and one `road_speed_estimates.txt` per SpaceNet 3 AOI. Each row holds the size, ETag, and SHA-256. The last run found 42 files present and downloaded 10,029. The bucket dropped eight connections (six `RemoteDisconnected`, two `ConnectionResetError`), and urllib3 retried each one. The link delivered 1.0 to 1.8 MB/s. |
| Massachusetts | `orx data massachusetts` | The run downloaded 49 test images and 49 maps (98 files, 0.44 GB) and resampled them to 0.6 m (2500 x 2500 px). The first run failed with two read timeouts on the Toronto server, and the second run resumed and finished. A third run skipped all files. |
| DeepGlobe | `orx data deepglobe` | The user placed a Kaggle API token in `~/.kaggle/access_token` on 2026-12-05, and Kaggle accepted it. The license check (decision 17) found that both DeepGlobe license agreements expired on 2019-07-31. The download was stopped at 690 MB of 3.79 GB. After the user's decision (decision 18), the next run failed on the partial archive (problem 6). The run after the fix took 25 min 49 s. `results/data/manifest_deepglobe.csv` lists 14,798 files with 4.12 GB: 6,226 train image and mask pairs, 1,243 validation images, 1,101 test images, `class_dict.csv`, and `metadata.csv`. All 6,226 train tiles were resampled to 0.6 m. A sample of 40 tiles has 853 x 853 px images and masks with the values 0 and 1. A rerun took 4.5 s and reused all hashes and tiles. |
| OSM snapshots | `orx data osm --aoi khartoum paris mumbai moscow vegas shanghai` | All 12 snapshots finished against the VK Maps instance `https://maps.mail.ru/osm/tools/overpass/api` with one query per 0.05 degree cell. They hold 48,936 ways at the imagery dates and 126,433 ways at 2026-12-05 over 1,191.6 km² of query area. Every `timestamp_osm_base` lies between 2026-12-05T15:32:36Z and 2026-12-05T17:28:35Z. The instance answered 97 attempts with HTTP 504, and each repeat succeeded. |
| OSM snapshot manifest | `orx data osm` | `results/data/osm_snapshots.csv` now holds the SHA-256 of each snapshot file. The rerun reused all 12 cached snapshots. |
| Unit tests | `uv run pytest` | All 112 tests pass in 56.9 s. The new data tests found one bug (`road_width` wrote into a read-only array when no `width` tag was missing), which is fixed. |
| Overpass unit tests | `uv run --no-sync pytest tests/test_osm.py` | All 49 tests pass. The 24 new tests found one bug: `grid_cells` widened a cell's bounds when the area touched the cell only along an edge. It is fixed. |
| CI | push of commit 49edbc1 | Pass on Ubuntu, Windows, and macOS in run 47531560414. |
| CI | push of commit c4c2e37 | Pass on Ubuntu, Windows, and macOS in run 47537278234. |
| CI | pushes of commits 54b5fcf and 1c16cc4 | Pass on Ubuntu, Windows, and macOS in runs 47539448377 and 47539948397. |
| CI | pushes of commits 868ffbb, f0012e9, and 9ba01c0 | Run 47551298100 (868ffbb) and run 47552213600 (9ba01c0) pass on Ubuntu, Windows, and macOS. Run 47552055448 (f0012e9) was cancelled by the newer push, because the workflow cancels runs in progress on the same branch. Commit 9ba01c0 contains f0012e9. |
| CI | push of commits 1f24f99 and 8749112 | Run 47561320964 passes on Ubuntu and Windows and fails on macOS. `test_card_matches_committed_results` found the class rows of one AOI in another order, because pandas sorts with an unstable quicksort by default. Commit 85a73d2 sorts by AOI order and row keys with a stable sort and adds a test with shuffled input. Run 47561998071 (commit 6f3ad4a, which contains 85a73d2) passes on Ubuntu, Windows, and macOS. |
| Khartoum end to end | `orx labels --aoi khartoum` and `orx split --aoi khartoum` | All 283 chips were processed in about 30 s with 8 workers, each 629 or 630 px wide and 649 or 650 px high. Block split: 198 train, 29 val, and 56 test chips. Of these chips, 248 pass the minimum valid fraction and 281 pass the tile filter. The QA mosaic shows the images, the human labels, and the current OSM labels in place. |
| Real-chip check | `process_chip` on three Khartoum chips | Images and human labels align (visual check). Among the first 205 Khartoum chips, 46 have less than 60% valid pixels, and some have none. |
| Mumbai and Moscow labels | `orx labels --aoi mumbai moscow --workers 8` | 1,016 Mumbai and 1,353 Moscow chips processed, none missing. |
| Vegas and Shanghai labels | `orx labels --aoi vegas shanghai --workers 8` | A first run during the download processed the 848 Vegas chips present. The run after the download processed the remaining 141 Vegas chips in 48 s and all 1,198 Shanghai chips in at most 84 s, by the log timestamps. `processed.parquet` now holds all 5,149 chips once each. |
| Four-city split | `orx split --aoi khartoum paris mumbai moscow` | Interim check before Vegas and Shanghai finish downloading. Moscow has the highest disagreement at the 3 m tolerance: 61.4% omission and 66.3% commission for the current snapshot, with a median offset of 3.17 m. |
| Shift check | displacement vectors from human samples to the nearest OSM line, 4 AOIs | The median east and north components are below 1.0 m in every AOI and snapshot, against median distances of 1.72 to 3.44 m. The offsets therefore vary in direction, and a georegistration shift does not explain them. The check is now part of the noise table (decision 11). |
| Massachusetts label width | skeleton and distance transform on the 49 test maps | Road pixels are 5 to 7 px wide at 1 m (5th percentile 5.0, median 5.3, 95th percentile 7.0 px). The fixed OSM labels are 3 m wide. |
| Full split | `orx split` | Done in 4 min 6 s for all six AOIs. The block split has 3,597 train, 527 val, and 1,025 test chips. Of the train chips, 2,795 pass both filters. Of the val and test chips, 483 and 967 have human labels and valid imagery. Pooled over the six AOIs, current OSM has 48.8% omission and 49.0% commission at 3 m. Date-matched OSM has 64.8% and 46.1%. All tables are in `docs/data_card.md`. |
| QA mosaic | visual check of `results/data/qa_mosaic.jpg` | The mosaic shows 24 chips, four per AOI. In the chips with roads, human and OSM lines follow visible roads. In Moscow chips 920 and 1074, OSM has lines around buildings without human lines. In Shanghai chip img50, human lines follow unpaved tracks without OSM lines. |
| Class table | exploratory script, then `orx split` | An exploratory script split commission by OSM class group and tested divided roads (open issue 4). The code then moved into `orx split` (decision 16). The rerun took 3 min 53 s. It reproduced the exploratory values in `results/data/noise_by_class.csv`, and every earlier output kept its MD5 hash. |
| Data card | `orx card`, then prose by hand | `orx card` filled 11 tables from `results/data` and `processed.parquet`. mechcheck on the card reports 0 errors, 0 warnings, and 17 info notes. Three notes led to fixes: an abbreviation before its definition, the ambiguous phrase "one way identity", and the repeated word in "one-way way". A cross-check against the tables found one prose number that differed by rounding (50.9% against 50.8%). It is fixed. The remaining notes concern code names, bare URLs, and straight quotes, which Markdown renders correctly. |
| Unit tests | `uv run pytest` | All 149 tests pass in 15.6 s. |
| Unit tests | `uv run pytest` | All 152 tests pass in 53 s after the DeepGlobe download tests were added. |
| CI | pushes of commits 155c018 and 5d4402b | Run 47570217256 passes on Ubuntu, Windows, and macOS. |

### Decisions and deviations

1. The current OSM snapshot is an Overpass attic query at 2026-12-05 instead of Overture segments. Both snapshots then share one query, one tag schema, and the same way identifiers, so M4 measures the label date alone. Overture segments carry no `lanes` tag, which the class-aware widths (M3) need. The fixed date keeps the current snapshot reproducible.
2. Chips are warped to the UTM zone of their AOI at exactly 0.6 m with grid origins on multiples of 0.6 m. The raw chips use 2.7e-6 degree pixels on both axes, so they are narrower than tall in metres. A Khartoum chip becomes 630 x 650 px instead of the plan's 650 x 650 px.
3. The 2nd to 98th percentile stretch also applies to the 8-bit SpaceNet 5 chips, so every AOI shares one radiometric mapping. Pixels without data stay 0 and are ignored (255) in every label set.
4. The 231 chips without human labels can enter OSM-supervised training and never enter validation or test.
5. The ohsome API was a candidate for historical snapshots. Its v1 endpoints were retired on 2026-11-30, and v2 requires an API key from an account. It is not used.
6. `orx data osm` sends its own Overpass QL instead of using osmnx. Each 0.05 degree grid cell gets one query for road ways with inline geometry (`out tags geom`). A cell that hits the server's memory or time limit splits into four, up to three times. Any other error remark repeats the query, and no response with a remark enters the cache or a snapshot. The cache key holds the server URL and the query text, and each snapshot's metadata records the server and its `timestamp_osm_base`.
7. The snapshots come from the VK Maps Overpass instance. On a test box in Khartoum (15.55 to 15.60 N, 32.50 to 32.55 E) it returned 1,503 ways at 2015-04-13 and 2,872 ways at 2026-12-05, so it serves attic data. Its database was current (`timestamp_osm_base` 2026-12-05T15:30:36Z).
8. Chips need a valid imagery fraction of at least 0.25 (`min_valid_frac`) to enter training or evaluation. Most pixels of such a chip are ignore pixels in every label set. The tile filter (at least 25 OSM ways in the zoom 15 tile) applies to OSM-supervised training only, because a filter on validation and test chips would restrict evaluation to well-mapped areas. `results/data/chips.csv` holds both flags, and `results/data/chip_counts.csv` counts the usable chips per AOI and split.
9. The QA mosaic samples four chips per AOI among chips with human labels and enough valid imagery. `orx split` draws it, because only that step knows both filters.
10. Chip sizes at 0.6 m differ by AOI. SpaceNet 3 chips use 2.7e-6 degree pixels, Moscow chips 3.1116e-6 degree pixels, and Mumbai chips 2.8104e-6 degree pixels. Khartoum chips measure 629 to 630 x 649 to 650 px, Paris chips 434 to 436 x 655 to 656 px, Mumbai chips 650 to 652 x 682 to 684 px, and Moscow chips 437 to 441 x 758 to 760 px. Paris and Moscow chips are narrower than the 512 px training crop. `RandomCrop` with `pad_if_needed` pads them with image value 0 and label 255, so the padding never enters the loss. The plan's figure of 650 px per chip holds only near the equator.
11. The noise table reports the median east and north components of the vector from each human sample to the nearest OSM point. A georegistration error between the imagery and OSM would show as a shift. Placement differences in varying directions give a shift near zero.
12. osmnx and overturemaps left the dependencies. `affine`, `torchmetrics`, and `urllib3` are now declared, because the code imports them directly.
13. `orx split` also writes `results/data/noise_per_chip.csv` with the matched samples, median offset, and median shift of every training chip for both snapshots. Local misregistration shows in these per-chip medians and cancels out in the AOI medians. Over all six AOIs, the median length of the per-chip shift against current OSM is 0.10 m in Vegas, 0.68 m in Khartoum, and 1.22 to 1.52 m in Paris, Shanghai, Moscow, and Mumbai.
14. The noise table splits omission and commission at the 10 m offset window. The part beyond 10 m counts length without any line of the other source within 10 m. The part between 3 and 10 m counts length whose nearest counterpart lies 3 to 10 m away.
15. `orx card` fills the tables of `docs/data_card.md` from the CSVs in `results/data`. Each table sits between the markers `<!-- table: <title> -->` and `<!-- /table -->`, and the command keeps all other text. The chip size table also needs `processed.parquet`. `tests/test_card.py` checks that the committed card matches the committed CSVs. Numbers in the prose stay manual.
16. `orx split` also writes `results/data/noise_by_class.csv`. It splits commission by the class group of each OSM way. For human samples with an OSM way within 10 m, it gives the share at 3 to 10 m by the class group and by the `oneway` tag of the nearest way.
17. DeepGlobe license check. The Kaggle mirror gives its license as "Other (specified in description)" and names three documents, which were read from http://deepglobe.org/docs/ on 2026-12-05. The DigitalGlobe Internal Use License Agreement and the Facebook Annotation License Agreement both expired on 2019-07-31. On expiration, the DigitalGlobe agreement requires permanent deletion of the imagery and its derivatives and a written certification within ten days (Section 11). Its definition of a commercial purpose includes use in any book, news publication, or journal (Section 13). The Annotation License ties the masks to internal use with the imagery and the competition (Section 1). No document mentions trained models. The download was stopped, and the use of DeepGlobe waits for the user's decision.
18. On 2026-12-05 the user decided to use DeepGlobe despite the expired license agreements (decision 17). The data and its derivatives stay internal and are never redistributed. Weights trained on DeepGlobe are never released. Figures show no DeepGlobe imagery or masks, and reports give DeepGlobe results as metrics only.

### Problems found and fixed

1. On 2026-12-05 `overpass-api.de` answered 502 "at capacity" and let `/api/status` time out. osmnx waited for `/api/status` with the request timeout (900 s) before each query, so the first run stalled. A trial of two public instances returned the same 538 ways for an attic query in Khartoum. `orx data osm` checks that the server's `timestamp_osm_base` is not older than the snapshot date.
2. osmnx sends one statement per tag value plus node recursion. On attic queries `lz4.overpass-api.de` answered such queries with "runtime error: Query run out of memory using about 2048 MB of RAM". osmnx does not cache a response with a remark, but it merges the response's empty element list into the result, so ways would be lost without an error. The run was stopped before any snapshot was written. Decision 6 replaced osmnx.
3. `overpass-api.de` resolves to two servers. osmnx pins one address per host, and `z.overpass-api.de` (162.55.144.139) timed out on connect after 900 s. Later on 2026-12-05 `lz4.overpass-api.de` also stopped accepting connections from this network, and `overpass.private.coffee` answered "runtime error: open64: 2 No such file or directory /opt/osm/db//osm3s_osm_base". Earlier that day `overpass.private.coffee` served data from 2026-07-28. Decision 7 records the server used. Requests now use a 30 s connect timeout.
4. `orx labels --aoi paris` failed with `TypeError: unsupported operand type(s) for /: 'WindowsPath' and 'float'`. The 53 Paris chips without human labels carry NaN in `raw_label`, and NaN counts as true in Python. The check now tests for a string. The rerun processed all 310 Paris chips and wrote 257 human label rasters.
5. `orx card` sorted rows with the unstable default sort of pandas, so the class rows of one AOI came out in another order on macOS (CI run 47561320964). The card now sorts by AOI order and row keys with a stable sort.
6. After the stopped DeepGlobe download, `orx data deepglobe` failed with `FileExistsError: output_dir is not empty: D:\orx\data\raw\deepglobe. Set force_download=True to replace it.` kagglehub refuses a non-empty output directory, and the 690 MB partial archive was still there. The downloader now forces a fresh download when the raw directory holds leftovers of an incomplete run.

### Open issues

1. Massachusetts labels are 5 to 7 m wide, and the fixed OSM labels are 3 m wide. Pixel IoU on Massachusetts therefore depends on the label width, and DeepGlobe surface masks are wider than the OSM labels. Phase 4 checks how the paper evaluated Massachusetts and reports the label width it uses.
2. The paper rasterized SpaceNet labels as Singh et al. (2018) did. Phase 4 checks that rasterization against `human_fixed` and reports both versions if they differ.
3. The Phase 2 manifests must apply the `pass_valid` and `pass_tile_filter` flags of `results/data/chips.csv`. Closed by Phase 2 decision 2.
4. Moscow and Mumbai have the largest 3 to 10 m classes, with 43.0% and 42.9% of human length against current OSM. Their AOI median shift components lie below 1.0 m. Divided roads do not explain the class: human samples nearest to a one-way OSM way fall at 3 to 10 m less often than samples nearest to a two-way OSM way (Moscow 48.3% against 53.8%, Mumbai 43.6% against 50.8%). In Moscow, the 3 to 10 m commission lies between 38.1% and 51.3% in each class group with more than 5% of the OSM length. Local misregistration is untested as the cause. Per-chip shifts exceed 2 m in 35.1% of Moscow chips and 26.7% of Mumbai chips. A test recomputes the distance classes after removing the median shift of each chip.
5. Vegas has the lowest omission (13.4%) and commission (20.1%) against current OSM. Its median per-chip shift is 0.10 m, against 0.68 to 1.52 m elsewhere. Training never uses the OSM labels of test chips, in the block split or in the LOCO schemes, so a shared source cannot leak test labels. If current OSM in Vegas derives from the SpaceNet labels, the Vegas OSM training labels would be close to human labels, and Vegas would overstate what OSM supervision gives in other AOIs. The median offset of 1.09 m argues against a direct copy. A check of the changeset sources of the Vegas ways added after 2015-10-22 can settle the question.
6. In every AOI, service ways have the largest commission beyond 10 m, from 18.0% in Vegas to 50.3% in Mumbai. The SpaceNet labels may omit driveways and parking aisles that OSM maps. Phase 2 decides whether service ways stay in the OSM training labels, and M3 needs the same decision. Phase 2 keeps service ways (Phase 2 decision 1). M3 remains open.
7. `orx split` recomputes all outputs on every run and ignores `--force`. A full run takes about 4 min.

Phase 1 acceptance status on 2026-12-05: SpaceNet 3, SpaceNet 5, both OSM snapshots, DeepGlobe, and Massachusetts are downloaded with SHA-256 manifests. Labels, the tile filter, the splits, the QA mosaic, and the data card are complete. DeepGlobe is used by the user's decision despite its expired license agreements (decisions 17 and 18). Phase 1 passed its acceptance criteria on 2026-12-05.

## Phase 2: reproduction (2026-12-05)

The design and the analysis plan of E-A1 are in `docs/preregistration.md`, committed before the first E-A1 run. The matrix file is `configs/matrix/e_a1.yaml`.

| Step | Command | Outcome |
|---|---|---|
| DeepGlobe split | `orx data deepglobe` | The rerun reused the download and the resampled tiles. It rewrote `manifest.csv` with 4,981 train, 622 val, and 623 test tiles. |
| E-A1 manifests | `load_manifest` for the four LOCO configurations | The training sets hold 2,799 (Vegas held out), 3,488 (Paris), 2,907 (Shanghai), and 3,423 (Khartoum) chips. The validation sets hold 384, 458, 391, and 458 chips. The test sets hold Vegas 939, Paris 235, Shanghai 997, and Khartoum 248 chips. Every image and label file exists. |
| Pilot 1 | `orx train --exp e_a1_osm_vegas --seed 0 name=pilot_e_a1_osm_vegas train.max_steps=2000 train.progress_bar=false` | Training reached step 999 at about 0.105 s per step. The run failed when the first validation started its workers: `OSError: [WinError 1455] The paging file is too small for this operation to complete. Error loading "C:\Users\localadmin\Desktop\open-road-extraction\.venv\Lib\site-packages\torch\lib\cudnn_engines_precompiled64_9.dll" or one of its dependencies.` See problem 1. |
| Pilot 2 | the same command with `--force`, 6 training workers, and 2 validation workers | Done in 269.6 s with validations at steps 999 and 1999. Validation IoU 0.199 and 0.203. Training ran at about 0.094 s per step. During the first validation the free commit was 12.7 GB, while a test run used the CPU at the same time. |
| Pilot evaluation | `orx eval --exp e_a1_osm_vegas --seed 0 --split val name=pilot_e_a1_osm_vegas train.max_steps=2000` | 384 val chips in 35.6 s. The pooled IoU of 0.2026 equals the best validation IoU during training. The pilots never touched a test split. |
| Evaluation memory | forward pass on random input (scratch script) | Peak GPU memory 3.18 GiB for one 2,528 px tile (Massachusetts size) and 1.75 GiB for four 864 px tiles (DeepGlobe size). |
| Unit tests | `uv run pytest` | All 200 tests pass in 23.6 s. A Sonnet subagent wrote the 48 new tests for the manifests, evaluation targets, statistics, report, matrix runner, and CLI. |
| CI | push of commit a47027c | Run 47573200714 passes on Ubuntu, Windows, and macOS. |
| DeepGlobe pilot | `orx train --exp e_a1_deepglobe --seed 0 name=pilot_e_a1_deepglobe train.max_steps=1000` | Training ran at about 0.44 s per step, against 0.094 s on SpaceNet. The pilot was stopped at about step 550 to fix the raster layout (problem 3). |
| Raster layout | scratch scripts on 60 DeepGlobe images and on 60 training samples per dataset, one thread, no other load | A training sample took 105.0 ms on DeepGlobe (image 50.1 ms, mask 46.4 ms) and 32.4 ms on SpaceNet (image 13.4 ms, mask 8.2 ms). The DeepGlobe images read in 49.7 ms as written, 18.7 ms as 256 px deflate tiles, 17.9 ms with horizontal differencing added, and 9.4 ms uncompressed. |
| CI | push of commit 9a8fd7c | Run 47574114180 passes on Ubuntu, Windows, and macOS. |
| Tiled rewrite | `python -c "from orx.data import deepglobe, massachusetts; deepglobe.prepare(force=True); massachusetts.prepare(force=True)"` | 6,226 DeepGlobe and 49 Massachusetts tiles rewritten in 40.7 min, while the first E-A1 run trained. The SHA-256 of the pixel arrays of 96 sampled images and masks and both manifests are identical before and after. |
| E-A1 start | `orx ablate --matrix e_a1` (commit 9a8fd7c) | Started at 21:57. The first run records commit 9a8fd7c without changed code (`git_dirty_code: []`). |
| E-A1 seed 0, SpaceNet | the same batch | The four SpaceNet runs of seed 0 trained 20,000 steps in 2,096 to 2,367 s each. The best validation IoU was 0.234 with Vegas held out (step 4,000), 0.283 with Paris (step 10,000), 0.302 with Shanghai (step 7,000), and 0.273 with Khartoum (step 11,000). With Vegas held out, the validation IoU fell to between 0.196 and 0.209 from step 14,000 on. |
| E-A1 seed 0, DeepGlobe | the same batch | Training ran at 0.605 s per step (steps 1,049 to 1,249 in 121 s). The GPU was at 1 % utilization, and each of the 6 workers used about 0.2 cores. The validation IoU after 1,000 steps was 0.474. The batch was stopped at step 1,599 on 2026-12-06 at 00:42. See problem 4. |
| Open time | scratch script `read_bench.py 30`, with and without `GDAL_DISABLE_READDIR_ON_OPEN=EMPTY_DIR`, while the DeepGlobe run trained | Opening a raster took 254.6 ms on DeepGlobe and 47.2 ms on SpaceNet. With the option, it took 4.2 ms and 5.3 ms. The image read after the open took 5 to 15 ms. |
| Read check | scratch script `verify_read_env.py 150 100`, no other load | `read_raster` with the option returns the same arrays as a plain read for 839 of 839 rasters: DeepGlobe and Massachusetts images and masks, SpaceNet images, and both SpaceNet label sets. One augmented training sample takes 31.6 ms on DeepGlobe and 43.3 ms on SpaceNet in one process. |
| Unit tests | `uv run pytest` | All 203 tests pass in 21.8 s. |
| CI | push of commit cdba1f8 | Run 47589694221 passes on Ubuntu, Windows, and macOS. |
| E-A1 restart | `orx ablate --matrix e_a1` (commit cdba1f8) | Started at 00:48. The batch skipped the four finished runs. The DeepGlobe run of seed 0 records commit cdba1f8 without changed code and trained steps 1,049 to 1,249 in 11 s, against 121 s before the fix. Its validation IoU after 1,000 steps was 0.457, against 0.474 in the stopped run with the same seed. Training seeds all RNGs (`seed_everything`) and does not request deterministic CUDA kernels. |
| E-A1 batch end | the same batch | All 15 runs finished training, and 53 of the 54 evaluations succeeded by 05:20. The evaluation of the Paris-held-out run of seed 1 on Massachusetts failed: `torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 392.00 MiB. GPU 0 has a total capacity of 15.92 GiB of which 2.13 GiB is free. [...] 12.36 GiB allowed; Of the allocated memory 11.75 GiB is allocated by PyTorch`. See problem 5. |
| Failed evaluation | `python -c "evaluate(load_config('e_a1_osm_paris'), 1, target='massachusetts')"` in a new process (commit cdba1f8) | IoU 0.316 on the 49 Massachusetts test tiles. Peak GPU memory was 3.20 GiB. After the call returned, 0.48 GiB stayed allocated until `gc.collect()` freed it. |
| Memory check | scratch: `load_module` and one forward pass on a 2,528 px tile, after the fix of problem 5 | 0.12 GiB allocated after loading, a peak of 2.83 GiB, 0.12 GiB after `del`, and 0 after `free_cuda_memory()`. |
| Unit tests | `uv run pytest` | All 204 tests pass in 27.7 s. |
| Report | `orx report --matrix e_a1` | The first attempt failed: `omegaconf.errors.ConfigAttributeError: Missing key on full_key: report.tests[0].on`. See problem 6. After the fix, the report collected 15 runs into `results/runs/` and wrote `results/e_a1/` and the tables of `docs/report.md`. |
| Exploratory metrics | `orx report --matrix e_a1 --no-collect` after adding pixel precision, pixel recall, and the predicted and label widths | The added metrics come from the tile counts of the existing evaluations. The preregistered metrics are unchanged. |
| Unit tests | `uv run pytest` | All 206 tests pass in 21.5 s. |
| Prose check | `mechcheck check` on `docs/report.md`, converted with the scratch script `md2tex.py` | 0 errors and 0 warnings. Four notes concern the spacing after `et al.` in LaTeX. One note flags `OSM` as never introduced after "OpenStreetMap (OSM)". A minimal file reproduces this note with mechcheck 0.2.0, while "Areas of interest (AOIs)" passes. See open issue 4. |

### Decisions and deviations

1. E-A1 follows `docs/preregistration.md`. The DeepGlobe challenge never released its validation and test masks, so the 6,226 labeled tiles are split into train, val, and test at 0.8, 0.1, and 0.1 by a seeded hash of the tile id. Service ways stay in the OSM training labels, as in the road filter of the plan (open issue 6 of Phase 1).
2. Track A manifests are built at run time from `results/data/chips.csv` and the data config (`data.manifest: null`). The build recomputes the tile filter and the valid-imagery flag from the config, which closes open issue 3 of Phase 1. Each run stores its manifest in the run directory and the manifest hash in `run.json`. A resumed run with another manifest stops with an error.
3. `eval.targets` names evaluation sets by data config, split, and `data.*` overrides. `orx eval --target <name>` writes `eval_<name>_<ckpt>.json` and the per-tile counts. Evaluation pads the tiles of a batch to a common size (`pad_collate`), because chip sizes differ by AOI.
4. `orx ablate --matrix <name>` trains every experiment and seed of a matrix file, seed by seed, and then evaluates every target. A failed run is logged, and the batch continues. `orx report --matrix <name>` copies the run outputs into `results/runs` and writes `runs.csv`, `summary.csv`, and `tests.csv` to `results/<matrix>/`. The statistics are in `orx.stats`.
5. The config hash leaves out `train.max_steps`, `train.progress_bar`, `eval.targets`, and `eval.num_workers`. A finished run then stays valid when an evaluation target is added.
6. An experiment file can extend another with `extends: <name>`. The E-A1 files extend `configs/exp/_e_a1.yaml`.
7. The DeepGlobe run of seed 0 restarts from step 0 after the fix of problem 4. The stopped run is kept in `runs/_aborted/e_a1_deepglobe/seed0_readdir`. The four SpaceNet runs of seed 0 ran before the fix and record commit 9a8fd7c. The fix leaves every pixel array unchanged.

### Problems found and fixed

1. Pilot 1 ran out of commit memory. The commit limit is 179 GB (64 GB RAM and a 115 GB page file). The lighting app SignalRgb held 92 GB of committed memory (running since 2026-11-18, growing by about 0.6 GB per hour), and Windows Terminal held 13 GB. Each DataLoader worker commits about 1.8 GB, because importing torch loads the CUDA libraries. The 8 training workers and the 8 validation workers exceeded the free commit at the first validation. Training now uses 6 workers, and validation and `orx eval` use 2 (`eval.num_workers`).
2. Windows starts DataLoader workers one after another, each in about 10 s, because each worker imports torch. `orx.data.dataset` also imported Lightning, for 11.0 s per import. `TileDataModule` moved to `orx.data.datamodule`, and the import of `orx.data.dataset` now takes 8.7 s. Both times were measured while the pilot trained.
3. `write_tif` wrote the DeepGlobe and Massachusetts rasters in the default GeoTIFF layout of 3-row strips, which made DeepGlobe training data-bound. The writer now uses 256 px deflate tiles with horizontal differencing, as the SpaceNet chips do. `deepglobe.prepare(force=True)` and `massachusetts.prepare(force=True)` rewrote all files.
4. The tiled layout left DeepGlobe training data-bound at 0.605 s per step. On every open, GDAL lists the directory of the file to look for sidecar files. The data drive D: is formatted exFAT, and each DeepGlobe folder holds 6,226 files. While 6 workers read at once, an open took 254.6 ms. `read_raster` now sets `GDAL_DISABLE_READDIR_ON_OPEN=EMPTY_DIR`, and an open takes 4.2 ms. The processed rasters have no sidecar files. Problem 3 had measured reads in a single process. The tiled layout shortened an image read from 49.7 ms to 18.7 ms there, and the cost of the open under concurrent workers stayed unmeasured.
5. The evaluation stage of `orx ablate` ran out of GPU memory. `load_module` loaded the whole checkpoint onto the GPU, the optimizer state included, and the loaded module sits in a reference cycle. Each evaluation left 0.48 GiB allocated until the cyclic garbage collector ran. The failed evaluation was the 22nd of the stage, and training had capped the process at 12.36 GiB. `load_module` now loads on the CPU and moves only the model to the GPU. `orx ablate` and `orx eval` call `free_cuda_memory()` after every evaluation. The leak changed no computed value, so the 53 other evaluations stand.
6. YAML 1.1 reads the key `on` as the boolean `true`. The test key `on` of `configs/matrix/e_a1.yaml` therefore never reached `orx report`. The unit tests wrote their matrix with `OmegaConf.to_yaml`, which quotes the key, so they passed. The key is now `targets`, and a test loads the real matrix file and checks that its groups and targets resolve.

### Results

H1 is not supported. The OSM arm reaches a higher tile IoU than the DeepGlobe arm on Vegas (r = 0.85). The DeepGlobe arm reaches a higher tile IoU on Paris (r = -0.65), Shanghai (r = -0.67), Khartoum (r = -0.65), and Massachusetts (r = -1.00). All Holm-adjusted p values are below .001. The pooled IoU of our OSM arm lies below the paper on all six targets, and that of our DeepGlobe arm lies above the paper on all five targets with a paper value. `docs/report.md` gives the tables, the exploratory analysis, and the deviations.

Phase 2 used 7.5 GPU-hours: 2.75 h for the first batch until its stop, 4.55 h for the restarted batch, 0.20 h for the last pilot sessions, and about 1 min for the repeated evaluation. Pilot 1 was not timed.

Phase 2 acceptance status on 2026-12-06: E-A1 is complete with 15 runs and 54 evaluations. `docs/report.md` compares the results with the table of the paper, reports the test of H1, and lists the nine deviations from the paper and three from the preregistered protocol. Phase 2 passed its acceptance criteria on 2026-12-06.

### Open issues

1. SignalRgb keeps growing in committed memory. A restart of SignalRgb by the user would free about 92 GB of commit. The E-A1 runs fit in the remaining commit with 8 workers in total.
2. C: has 10 GB free. The page file on C: is system managed at 118 GB, and the commit limit is 192 GB. During E-A1 training the committed memory reached 182 GB. If the page file cannot grow, a run can fail with WinError 1455. A failed run resumes from its last checkpoint.
3. On the SpaceNet cities, the OSM arm predicts roads 1.7 to 2.7 times as wide as the test labels, although it trained on 3 m lines. The DeepGlobe arm predicts 2.4 to 3.6 times the label width. The cause of the width of the OSM arm is untested.
4. mechcheck 0.2.0 flags an abbreviation as never introduced when its full term is one CamelCase word, as in "OpenStreetMap (OSM)". The fix belongs upstream in M-Colley/mechcheck.

## Phase 3: modernization and ablation (2026-12-06)

The designs and tests of E-A2 to E-A5 (H2a to H2e) are in `docs/preregistration.md`, committed in c21f674 before the first Phase 3 run. The matrix files are in `configs/matrix/`.

| Step | Command | Outcome |
|---|---|---|
| CI | push of commit c21f674 | Run 47638544607 passes on Ubuntu, Windows, and macOS. |
| Encoder benchmark | scratch script `bench_candidates.py`, bf16, 512 px crops, model step only | Step time at batch 8: B0 0.0754 s, B0 with BatchNorm 0.0627 s, ConvNeXt-T U-Net 0.0753 s (4.46 GB), Satlas Swin-V2-B U-Net 0.327 s (10.55 GB), DINOv2 ViT-B DPT 0.188 s (9.34 GB) and 0.215 s with activation checkpointing (6.81 GB). DINOv3 ViT-L DPT ran out of memory at batch 8 without checkpointing and took 0.51 s with it (11.06 GB). |
| Pilots | `orx train --exp p3_b0_<encoder> --seed 0 --force name=pilot_p3_b0_<encoder> train.max_steps=20 train.val_every_steps=20 train.progress_bar=false` | ConvNeXt 178 s and validation IoU 0.096, DINOv2 173 s and 0.0, Satlas 181 s and 0.090. The first DINOv3 pilot failed while saving its checkpoint: `OSError: [Errno 28] No space left on device`. See problem 1. The second DINOv3 pilot took 192 s, and its validation IoU was 0.0. Both DINO pilots predicted no road pixel after 20 steps. |
| CI | push of commit e9f6ae8 (with 4c5ab38) | Run 47641593274 passes on Ubuntu, Windows, and macOS. |
| E-A2 start | `orx ablate --matrix e_a2 --stage train` in the worktree `D:/orx/wt/e_a2` at e9f6ae8 | Started at 11:02. The batch runs from a frozen worktree, because DataLoader workers on Windows import the code from disk. `PYTHONPATH` points to the worktree. The environment variables `GIT_CONFIG_COUNT`, `GIT_CONFIG_KEY_0=safe.directory`, and `GIT_CONFIG_VALUE_0` let git read the worktree on the exFAT drive, so `run.json` records the commit. |
| E-A2 DINOv2 | the same batch | The run failed at its first validation (step 1,000) at 11:08: `RuntimeError: DataLoader worker (pid(s) 31436) exited unexpectedly`. The worker had raised `MemoryError` while importing scipy. See problem 2. Its training Dice loss at step 999 was 0.592, against 0.790 for B0, so the DPT setup learns. The batch continued with B0. |
| Centerlines | `python -c "from orx.data.labels import centerlines; centerlines()"` | 4,918 chips with human labels in 2 min 4 s. 432 chips have no road. The clipped centerlines total 8,882 km. |
| Unit tests | `uv run pytest` and `orx smoke` | All 253 tests pass in 234 s while E-A2 trained. The smoke run passes every check except the time limit: 366 s under the load of E-A2 training and the pilot evaluation. A Sonnet subagent wrote the tests for the evaluation, the metrics conventions, the components M2 to M6, the block subsets, and the M5 targets. |
| Pilot APLS evaluation | `orx eval --exp p3_b0_convnext --seed 0 name=pilot_p3_b0_convnext train.max_steps=20 train.val_every_steps=20 --target val` | The first attempt failed in the vendored APLS code: `AttributeError: 'MultiGraph' object has no attribute 'node'`. See problem 3. |
| APLS runtime | `orx eval --exp p3_b0 --seed 0 name=_probe_p3_b0 --target val` on a copy of the B0 checkpoint at step 15,000 | 365 s in total. The APLS stage took 162 s for 483 chips with 8 worker processes, while E-A2 trained. The probe run was deleted. |
| M5 dry run | `pseudo_labels(load_config('p3_b0_m5', ['pseudo.teacher=_tmp_pilot_teacher']), 0)` with the ConvNeXt pilot as a temporary teacher | The first attempt failed in skan: `ValueError: index pointer size 0 should be 1`. See problem 4. After the fix, the table of tau_high, the choice of 0.9, and 2,795 targets were written. The targets keep every OSM road pixel. The dry-run labels and the temporary config were deleted. |
| CI | push of commit 0e6e75e | Run 47648285134 passes on Ubuntu, Windows, and macOS. |
| E-A2 B0 | the E-A2 batch | B0 finished 20,000 steps in 3,425 s. Its best validation IoU is 0.2846. |
| Queue | scratch launcher in the worktree `D:/orx/wt/p3b` at 0e6e75e: `orx ablate --matrix e_a2 --stage train`, then `--stage eval`, then `orx ablate --matrix e_a3_stage1 --stage train` and `--stage eval` | Waits for the E-A2 batch to exit. The DINOv2 run left no checkpoint and restarts from step 0. The config hashes of the six E-A2 runs are equal under e9f6ae8 and 0e6e75e. |
| E-A4 configs | `configs/matrix/e_a4.yaml` | The arms train on 294 chips (10% of the blocks), 857 chips (30%), and 3,447, 3,067, and 2,313 chips at tile filter thresholds of 0, 10, and 50 ways. B0 trains on 2,795 chips at 25 ways. The counts match the preregistration. |
| Phase 3 report code | `orx report --matrix <name>` for a matrix with `report.kind: phase3` | `orx.analysis` averages each chip's metric over the seeds of an arm, runs the comparisons of a matrix (the Holm family, exploratory tests, and descriptive differences), checks non-inferiority, applies the decision rules of the preregistration, and makes the M1 selection. `orx.figures` draws the metric bars with CIs, the qualitative grid at quantiles of a paired difference, and the failure cases. A synthetic check of the E-A2 tables found the bootstrap problem 7. A Sonnet subagent wrote `figures.py` and its tests, and another wrote `tests/test_analysis.py`. Its 51 tests found one defect: an empty block table made pandas warn about a dtype change. It is fixed. The report, analysis, figure, and statistics tests pass (88 tests). |
| E-A5 template | `configs/exp/_e_a5.yaml`, checked on B0+M5 and B0+M6 as stand-ins for the final model | The fine-tuning sets hold 48, 187, and 354 of the 3,324 training chips with human labels, and each lies inside the next. The template sets the human labels, the learning rate of 2e-5, 100 warmup steps, 2,000 steps, validation every 200 steps, and no self-training. The arms are written once the final model is known. |
| CI | push of commits 14efa46 and 52f26bd | Run 47652125332 of 52f26bd passes on Ubuntu, Windows, and macOS. Run 47651961364 of 14efa46 was cancelled by the newer push. |
| E-A2 training | the E-A2 batch | The batch exited with code 1 after 19,055 s, at 16:19. Four runs finished 20,000 steps: B0 in 3,425 s (best validation IoU 0.2846), B0 with BatchNorm in 2,045 s (0.2783), ConvNeXt-T in 2,403 s (0.2814), and Satlas in 10,613 s (0.2799). DINOv3 failed at 16:19:50, 2 min after its start, in the backward pass of a training step: `torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 512.00 MiB. [...] 11.33 GiB allowed; Of the allocated memory 8.55 GiB is allocated by PyTorch, and 2.38 GiB is reserved by PyTorch but unallocated.` See problem 9. |
| E-A2 retry | the queue in `D:/orx/wt/p3b` | Started at 16:20 with DINOv2 from step 0. DINOv3 follows in the same process under the code of 0e6e75e. |
| Allocator check | scratch script `alloc_test.py` with torch 2.15.0+cu132 on Windows | With `PYTORCH_ALLOC_CONF=expandable_segments:True`, a 256 MiB tensor reserves 260 MiB, the 20 MiB page size of expandable segments. Without the setting it reserves 256 MiB. Under a cap of 1 GiB, a 2 GiB tensor raises an out-of-memory error in both modes. The setting takes effect when set after `import torch` and before CUDA initialization. |

### Decisions and deviations

1. Evaluation caches the road probabilities of every evaluation set as 8-bit maps (`probs_<set>_<ckpt>.npz`). The metrics, APLS, M5, and M7 read the cached maps. Each evaluation output stores its settings, and a change of settings recomputes it. Evaluations written before this change count as having the default settings.
2. APLS ignores pixels without imagery in the proposal as in the ground truth: the proposal graph is the skeleton of the thresholded prediction on valid pixels.
3. Component fragments (`configs/exp/_m2.yaml` to `_m6.yaml`) combine with `extends: [...]`. M3 and M4 set `data.label_noise` and `data.label_snapshot`, so their combination selects `osm_date_noise`. The config hashes of all E-A1 and E-A2 runs are unchanged.
4. The E-A5 subsets take whole blocks in the order of a seeded hash until they hold the fraction of the chips. Every AOI keeps at least one block. The 1%, 5%, and 10% subsets hold 48, 187, and 354 chips. The E-A4 subsets of 10% and 30% of the blocks hold 294 chips in 65 blocks and 857 chips in 189 blocks.

### Problems found and fixed

1. Lightning stages each checkpoint in the system temp directory on C:. The DINOv3 checkpoint with its optimizer state is 4.1 GB, and C: had 4.7 GB free. `LocalCheckpointIO` now writes a temporary file beside the target and renames it.
2. The commit charge reached 172.1 GB of a 185.6 GB limit, and C: had 0.25 GB free, so the page file could not grow. SignalRgb held 95 GB of committed memory. It restarted at 11:09:08, 14 s after the failure, and the committed memory fell to 80 GB. This session did not restart it. The pytest temp folders of this session held 4.2 GB on C: and were deleted. C: then had 11 GB free.
3. The vendored APLS code used `Graph.node`, removed in networkx 2.4, in `apls_utils.py`. The k-d tree path that uses it runs only for graphs with more than 1,000 nodes, so the unit tests had missed it. The five uses now read `G_.nodes[n]`. `PATCHES.md` records the change, and a test forces the k-d tree path.
4. The M5 targets passed isolated candidate pixels to skan, which fails on a skeleton without edges. Single-pixel components are now dropped first. They have no length.
5. The APLS wrapper returned 0 for an empty proposal when no ground truth path reached 10 m. Such chips are now undefined in every case, as the preregistration states.
6. C: fell to 3 GB free. The pytest temp folders held 11 GB: each run of the suite leaves 3.8 GB, mostly checkpoints of the training tests, and pytest keeps three runs. The folders were deleted, and `tmp_path_retention_policy = "failed"` now keeps the folders of failed tests only. C: then had 14 GB free.
7. `orx.stats.block_ci` bootstrapped the unweighted mean of the block means. The tables report the mean over chips, and the blocks hold different numbers of chips, so a reported mean could lie outside its own CI. A synthetic check of the Phase 3 tables showed a chip mean of 0.506 with a CI of [0.502, 0.522]. Each resample now draws whole blocks and takes the mean over their chips (sum of block sums over sum of block counts, paired BCa bootstrap). This is the 95% CI of the mean chip difference that the preregistrations name. With equal block sizes nothing changes. The E-A1 tables were regenerated: the Vegas CI moved from [0.039, 0.046] to [0.040, 0.046] and the Paris CI from [-0.072, -0.034] to [-0.078, -0.044]. All E-A1 conclusions stand. A test with unequal blocks covers the fix.
8. Commit 14efa46 contained five CSV files in `results/e_a2/` with synthetic values. They came from the synthetic check of the analysis code, not from any run. The check redirected `orx.report.results_dir` to a temp folder, while `orx.analysis` wrote its tables through `orx.paths.results_dir`. The next commit deleted the files. `orx.analysis` now writes through `orx.report.results_dir`, the function it reads through, and a test checks that redirecting it redirects the outputs. `docs/report.md` never held synthetic values: the check wrote to a temp copy.
9. DINOv3 ran out of GPU memory under the cap of `orx.envinfo.limit_cuda_memory`. The cap is 85% of the memory that is free when a run starts. It was 11.33 GiB, so other uses held 2.59 GiB of the 15.92 GiB at the start of the run. At 16:20, after the batch had exited, the desktop applications held 1.50 GiB. The caching allocator had split its segments and held 2.38 GiB of reserved but unallocated memory. The CLI now sets `PYTORCH_ALLOC_CONF=expandable_segments:True` before any command runs, unless the user has set an allocator configuration. Expandable segments grow in place instead of splitting. The cap and the model recipe are unchanged.

### Open issues

1. The page file on C: is system managed at 118 GB. It shrinks only after a reboot. C: has 14 GB free.
2. APLS on noisy predictions is slow. The APLS stage of the 20-step pilot evaluation ran for more than 40 min on 483 chips and was stopped. A trained B0 took 162 s for the same chips.
