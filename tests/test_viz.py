import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin

from orx.viz import qa_mosaic


@pytest.fixture(autouse=True)
def _env(tmp_path, monkeypatch):
    monkeypatch.setenv("ORX_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("ORX_ROOT", str(tmp_path / "repo"))


def write(path, arr):
    path.parent.mkdir(parents=True, exist_ok=True)
    profile = {
        "driver": "GTiff",
        "width": arr.shape[-1],
        "height": arr.shape[-2],
        "count": arr.shape[0] if arr.ndim == 3 else 1,
        "dtype": "uint8",
        "crs": "EPSG:32611",
        "transform": from_origin(0, 20, 1, 1),
    }
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(arr if arr.ndim == 3 else arr[None])


def test_qa_mosaic(tmp_path):
    root = tmp_path / "root"
    rng = np.random.default_rng(0)
    ids = ["AOI_2_Vegas_img1", "AOI_3_Paris_img2"]
    for cid in ids:
        write(root / "images" / f"{cid}.tif", rng.integers(1, 255, (3, 20, 20)).astype(np.uint8))
        mask = np.zeros((20, 20), np.uint8)
        mask[10] = 1
        write(root / "labels" / "osm_now_fixed" / f"{cid}.tif", mask)
    # human label exists for the first chip only
    write(root / "labels" / "human_fixed" / f"{ids[0]}.tif", np.eye(20, dtype=np.uint8))
    chips = pd.DataFrame({"id": ids, "aoi": ["vegas", "paris"]})
    out = qa_mosaic(chips, root, tmp_path / "out" / "qa.jpg", per_aoi=2, cols=2)
    assert out == tmp_path / "out" / "qa.jpg"
    assert out.read_bytes()[:3] == b"\xff\xd8\xff"
    assert out.stat().st_size > 1000
