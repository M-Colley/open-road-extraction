"""SpaceNet 3 and 5 road chips: PS-RGB imagery and road centerlines from the public bucket.

Imagery dates come from Van Etten et al. (2018, arXiv:1807.01232, Table 1) for SpaceNet 3, whose
Challenge 3 reused the Challenge 2 imagery, and from the SpaceNet AOI pages for SpaceNet 5.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from orx.data.download import RemoteFile, http_session, list_s3, mirror
from orx.paths import data_dir, results_dir

BUCKET = "https://spacenet-dataset.s3.amazonaws.com"
PRODUCTS = ("PS-RGB", "geojson_roads_speed")
SN2_TABLE = "Van Etten et al. (2018), arXiv:1807.01232, Table 1; SN3 reuses the SN2 imagery"


@dataclass(frozen=True)
class AOI:
    key: str
    name: str
    challenge: str
    date: str
    date_source: str


AOIS = {
    a.key: a
    for a in (
        AOI("vegas", "AOI_2_Vegas", "SN3_roads", "2015-10-22", SN2_TABLE),
        AOI("paris", "AOI_3_Paris", "SN3_roads", "2016-02-29", SN2_TABLE),
        AOI("shanghai", "AOI_4_Shanghai", "SN3_roads", "2015-06-06", SN2_TABLE),
        AOI("khartoum", "AOI_5_Khartoum", "SN3_roads", "2015-04-13", SN2_TABLE),
        AOI(
            "moscow",
            "AOI_7_Moscow",
            "SN5_roads",
            "2018-02-13",
            "https://www.spacenet.ai/moscow/ (catalog ID 1040010038B6B100)",
        ),
        AOI(
            "mumbai",
            "AOI_8_Mumbai",
            "SN5_roads",
            "2018-01-06",
            "https://www.spacenet.ai/mumbai/ (catalog ID 1040010036125500)",
        ),
    )
}


def raw_dir() -> Path:
    return data_dir() / "raw" / "spacenet"


def aoi_dir(aoi: AOI) -> Path:
    return raw_dir() / aoi.challenge / aoi.name


def relpath(f: RemoteFile) -> str:
    """spacenet/SN3_roads/train/AOI_2_Vegas/PS-RGB/x.tif -> SN3_roads/AOI_2_Vegas/PS-RGB/x.tif"""
    return f.key.removeprefix("spacenet/").replace("/train/", "/", 1)


def download(
    aois: list[str] | None = None, workers: int = 16, verify: bool = False, force: bool = False
) -> pd.DataFrame:
    """Download PS-RGB chips and road labels for the selected AOIs (default: all six).

    Labels come first, then the imagery of the smallest AOI first, so early AOIs are complete
    while later ones still download.
    """
    sess = http_session(workers)
    selected = [AOIS[k] for k in (aois or AOIS)]
    listing = {
        (a.key, p): list_s3(BUCKET, f"spacenet/{a.challenge}/train/{a.name}/{p}/", sess)
        for a in selected
        for p in PRODUCTS
    }
    labels = [f for (_, p), fs in listing.items() if p != "PS-RGB" for f in fs]
    images = sorted(
        (fs for (_, p), fs in listing.items() if p == "PS-RGB"),
        key=lambda fs: sum(f.size for f in fs),
    )
    files = labels + [f for fs in images for f in fs]
    out = results_dir() / "data"
    out.mkdir(parents=True, exist_ok=True)
    aoi_table = pd.DataFrame([asdict(a) for a in AOIS.values()])
    aoi_table.to_csv(out / "spacenet_aois.csv", index=False, lineterminator="\n")
    manifest = out / "manifest_spacenet.csv"
    return mirror(files, raw_dir(), relpath, manifest, workers, verify=verify, force=force)
