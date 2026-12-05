# Data card

This card lists every dataset, its license, and its role. Phase 1 data live under `ORX_DATA_DIR` (default `data/`), which is not committed. SHA-256 manifests and derived tables are committed in `results/data/`.

## Licenses

| Dataset | Role | License | Redistribution | Status |
|---|---|---|---|---|
| SpaceNet 3 roads: Vegas, Paris, Shanghai, Khartoum | Track A imagery; human labels for validation and test | CC BY-SA 4.0, stated at https://spacenet.ai/spacenet-roads-dataset/ | Derived label rasters share alike | Downloading (Phase 1) |
| SpaceNet 5 roads: Moscow, Mumbai | Additional training geography; out-of-distribution test | CC BY-SA 4.0, stated at https://spacenet.ai/sn5-challenge/ | Derived label rasters share alike | Downloading (Phase 1) |
| OpenStreetMap, two Overpass attic snapshots | Training labels | ODbL 1.0 (https://www.openstreetmap.org/copyright) | Derived databases stay ODbL; attribution "© OpenStreetMap contributors" | Querying (Phase 1) |
| DeepGlobe roads (Kaggle mirror `balraj98/deepglobe-road-extraction-dataset`) | Training data for the DeepGlobe baseline | Research terms; to verify at download | No redistribution | Waiting for the user's Kaggle token |
| Massachusetts roads (Mnih, 2013), test split | Out-of-distribution test | No license stated at https://www.cs.toronto.edu/~vmnih/data/; the page asks for a citation of the thesis | No redistribution | Downloaded |
| PDOK aerial orthophoto RGB, 8 cm | Track B imagery | CC BY 4.0 | With attribution | Phase 5 |
| BGT `wegdeel` | Drivable surface labels | Expected CC0 | To verify | Phase 5 |
| Rijkswaterstaat markings (`rws_1gis`) | Real marking labels | Expected CC0 | To verify | Phase 5 |
| DLR SkyScapes | Lane-marking benchmark | Non-commercial; registration | No redistribution | Phase 5; needs the user's registration |
| Argoverse 2 HD maps (optional) | Marking types, drivable areas, crosswalks | CC BY-NC-SA 4.0 | Non-commercial | Phase 5 |
| Synthetic layered scenes | Track B pretraining | Apache-2.0 (this project) | Yes | Phase 5 |
| Gold test set | Final Track B evaluation | CC BY 4.0 (this project) | Yes | Phase 5; needs the user |

Overture transportation segments are not used. Section "OSM snapshots" gives the reason.

## SpaceNet chips

The public bucket `spacenet-dataset` was listed over HTTPS on 2026-12-05. `orx data spacenet` downloads the PS-RGB chips and the `geojson_roads_speed` labels. `results/data/manifest_spacenet.csv` holds the size, ETag, and SHA-256 of every file.

| AOI | Challenge | PS-RGB chips | Chips with human labels | Pixel type | Imagery date | Date source |
|---|---|---|---|---|---|---|
| Vegas | SN3 | 989 | 981 | uint16 | 2015-10-22 | Van Etten et al. (2018), Table 1 |
| Paris | SN3 | 310 | 257 | uint16 | 2016-02-29 | Van Etten et al. (2018), Table 1 |
| Shanghai | SN3 | 1,198 | 1,028 | uint16 | 2015-06-06 | Van Etten et al. (2018), Table 1 |
| Khartoum | SN3 | 283 | 283 | uint16 | 2015-04-13 | Van Etten et al. (2018), Table 1 |
| Moscow | SN5 | 1,353 | 1,353 | uint8 | 2018-02-13 | https://www.spacenet.ai/moscow/ (catalog ID 1040010038B6B100) |
| Mumbai | SN5 | 1,016 | 1,016 | uint8 | 2018-01-06 | https://www.spacenet.ai/mumbai/ (catalog ID 1040010036125500) |
| Total | | 5,149 | 4,918 | | | |

SpaceNet 3 reuses the SpaceNet 2 WorldView-3 imagery in 400 m chips, so the SpaceNet 2 acquisition dates apply (Van Etten et al., 2018, arXiv:1807.01232). 231 SpaceNet 3 chips have imagery but no label file in `geojson_roads_speed` or in `geojson_roads`. These chips can serve OSM-supervised training and never enter validation or test.

All chips are 1300 x 1300 px in EPSG:4326 with equal spacing in degrees on both axes. The spacing is 2.7e-6 degrees for the four SpaceNet 3 AOIs, 3.1116e-6 degrees for Moscow, and 2.8104e-6 degrees for Mumbai. A pixel therefore spans fewer metres east to west than north to south, by the cosine of the latitude. Section "Images and labels" lists the chip sizes after warping to 0.6 m.
