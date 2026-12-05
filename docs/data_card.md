# Data card

No dataset is downloaded yet. Phase 1 adds counts, imagery dates with their sources, SHA-256 checksums, and the label noise table. The licenses below come from the build plan. Each license is verified against its source before download, and the status column records the result.

| Dataset | Role | License from the plan | Redistribution | Status |
|---|---|---|---|---|
| SpaceNet 3 roads: Vegas, Paris, Shanghai, Khartoum | Track A imagery; human labels for validation and test | CC BY-SA 4.0 | Derived label rasters share alike | Not downloaded; license not verified |
| SpaceNet 5 roads: Moscow, Mumbai | Additional training geography; out-of-distribution test | CC BY-SA 4.0 | Derived label rasters share alike | Not downloaded; license not verified |
| OpenStreetMap via Overpass at the imagery date | Training labels | ODbL | Derived databases stay ODbL; attribution "© OpenStreetMap contributors" | Not downloaded |
| Overture transportation segments | Current training labels | ODbL | As OpenStreetMap | Not downloaded |
| DeepGlobe roads | Training data for the DeepGlobe baseline | Research terms; check | No redistribution | Not downloaded; needs the user's Kaggle credentials |
| Massachusetts roads (Mnih, 2013) | Out-of-distribution test | Check terms | No redistribution | Not downloaded |
| PDOK aerial orthophoto RGB, 8 cm | Track B imagery | CC BY 4.0 | With attribution | Not downloaded |
| BGT `wegdeel` | Drivable surface labels | Expected CC0 | To verify | Not downloaded |
| Rijkswaterstaat markings (`rws_1gis`) | Real marking labels | Expected CC0 | To verify | Not downloaded |
| DLR SkyScapes | Lane-marking benchmark | Non-commercial; registration | No redistribution | Not requested; needs the user's registration |
| Argoverse 2 HD maps (optional) | Marking types, drivable areas, crosswalks | CC BY-NC-SA 4.0 | Non-commercial | Not downloaded |
| Synthetic layered scenes | Track B pretraining | Apache-2.0 (this project) | Yes | Not generated |
| Gold test set | Final Track B evaluation | CC BY 4.0 (this project) | Yes | Not annotated; needs the user |

## Synthetic smoke tiles

`orx smoke` writes 24 synthetic tiles of 128 x 128 px at a nominal ground sampling distance (GSD) of 0.6 m: 16 for training, 4 for validation, and 4 for testing. `src/orx/data/synth_roads.py` draws light gray polylines on smooth textured ground and rasterizes every road as a 5 px label. The tiles test the code path only and carry no information about real roads.
