"""Massachusetts Roads (Mnih 2013), test split: 49 aerial images and road maps at 1.0 m GSD.

Source: https://www.cs.toronto.edu/~vmnih/data/ . The page states no license, only a citation
request (Mnih, 2013, PhD thesis, University of Toronto). Use is limited to research.
`prepare` resamples the pairs to 0.6 m and marks large all-white no-data regions as ignore (255).
"""

from __future__ import annotations

import logging
import warnings
from concurrent.futures import ThreadPoolExecutor
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin

import cv2
import numpy as np
import pandas as pd
import rasterio
from rasterio.errors import NotGeoreferencedWarning
from scipy import ndimage

from orx.data.download import RemoteFile, http_session, mirror
from orx.paths import data_dir, results_dir

log = logging.getLogger(__name__)
BASE = "https://www.cs.toronto.edu/~vmnih/data/mass_roads/test/"
KINDS = ("sat", "map")
NATIVE_GSD = 1.0
TARGET_GSD = 0.6
MIN_WHITE_AREA = 10_000  # px at the native resolution
IGNORE = 255
MANIFEST_COLUMNS = ["id", "image", "mask", "split", "ignored_frac"]


class _Hrefs(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.hrefs: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "a":
            self.hrefs += [v for k, v in attrs if k == "href" and v]


def parse_hrefs(html: str, base: str, suffixes: tuple[str, ...] = (".tif", ".tiff")) -> list[str]:
    """Return absolute URLs of the image links in an index page, sorted and unique."""
    parser = _Hrefs()
    parser.feed(html)
    urls = {urljoin(base, h) for h in parser.hrefs if h.lower().endswith(suffixes)}
    return sorted(urls)


def raw_dir() -> Path:
    return data_dir() / "raw" / "massachusetts"


def out_dir() -> Path:
    return data_dir() / "massachusetts"


def resampled_size(size: int, native: float = NATIVE_GSD, target: float = TARGET_GSD) -> int:
    return round(size * native / target)


def white_ignore(img: np.ndarray, min_area: int = MIN_WHITE_AREA) -> np.ndarray:
    """Boolean mask of connected all-white regions with at least `min_area` px. img: (H, W, C)."""
    labels, n = ndimage.label((img == 255).all(axis=-1))
    if n == 0:
        return np.zeros(img.shape[:2], bool)
    areas = np.bincount(labels.ravel())
    big = areas >= min_area
    big[0] = False
    return big[labels]


def map_mask(raw: np.ndarray, ignore: np.ndarray) -> np.ndarray:
    """Road = 1, background = 0 (threshold 128), ignore = 255. raw: (H, W)."""
    mask = (raw >= 128).astype(np.uint8)
    mask[ignore] = IGNORE
    return mask


def resample_pair(
    img: np.ndarray, mask: np.ndarray, native: float = NATIVE_GSD, target: float = TARGET_GSD
) -> tuple[np.ndarray, np.ndarray]:
    """Resample (H, W, C) image bilinearly and (H, W) mask by nearest neighbour."""
    h, w = mask.shape
    size = (resampled_size(w, native, target), resampled_size(h, native, target))
    out_img = cv2.resize(img, size, interpolation=cv2.INTER_LINEAR)
    out_mask = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)
    return out_img.reshape(size[1], size[0], -1), out_mask


def write_tif(path: Path, arr: np.ndarray) -> None:
    """Write (H, W) or (H, W, C) uint8 as a tiled deflate GeoTIFF without CRS, via a temp file.

    256 px tiles with horizontal differencing, as for the SpaceNet chips. The default strip
    layout of 3 rows made reads several times slower.
    """
    arr = arr[..., None] if arr.ndim == 2 else arr
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".part.tif")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        with rasterio.open(
            tmp,
            "w",
            driver="GTiff",
            height=arr.shape[0],
            width=arr.shape[1],
            count=arr.shape[2],
            dtype="uint8",
            compress="deflate",
            predictor=2,
            tiled=True,
            blockxsize=256,
            blockysize=256,
        ) as dst:
            dst.write(np.moveaxis(arr, -1, 0))
    tmp.replace(path)


def read_tif(path: Path) -> np.ndarray:
    """Read a raster as (H, W, C)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        with rasterio.open(path) as src:
            return np.moveaxis(src.read(), 0, -1)


def _list_files(sess) -> list[RemoteFile]:
    files = []
    for kind in KINDS:
        r = sess.get(f"{BASE}{kind}/", timeout=60)
        r.raise_for_status()
        for url in parse_hrefs(r.text, f"{BASE}{kind}/"):
            files.append(RemoteFile(url=url, key=f"test/{kind}/{url.rsplit('/', 1)[1]}"))
    return files


def _with_sizes(files: list[RemoteFile], sess, workers: int) -> list[RemoteFile]:
    def head(f: RemoteFile) -> RemoteFile:
        try:
            r = sess.head(f.url, timeout=60, allow_redirects=True)
            size = int(r.headers.get("Content-Length", -1)) if r.ok else -1
        except Exception:
            size = -1
        return RemoteFile(f.url, f.key, size, f.etag)

    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(head, files))


def prepare(force: bool = False) -> pd.DataFrame:
    """Resample test pairs to 0.6 m GSD and write images, masks, and manifest.csv."""
    root, manifest = out_dir(), out_dir() / "manifest.csv"
    old = pd.read_csv(manifest).set_index("id") if manifest.is_file() else None
    rows = []
    for sat in sorted((raw_dir() / "test" / "sat").glob("*.tif*")):
        id_ = sat.stem
        img_out, mask_out = root / "images" / f"{id_}.tif", root / "masks" / f"{id_}.tif"
        cached = img_out.is_file() and mask_out.is_file() and old is not None and id_ in old.index
        if cached and not force:
            rows.append(old.loc[id_].to_dict() | {"id": id_})
            continue
        raw_map = next((raw_dir() / "test" / "map").glob(f"{id_}.tif*"))
        img, raw = read_tif(sat), read_tif(raw_map)[..., 0]
        if img.shape[:2] != raw.shape:
            raise ValueError(f"{id_}: image {img.shape[:2]} and map {raw.shape} differ")
        mask = map_mask(raw, white_ignore(img))
        img_r, mask_r = resample_pair(img, mask)
        write_tif(img_out, img_r)
        write_tif(mask_out, mask_r)
        rows.append(
            {
                "id": id_,
                "image": f"images/{id_}.tif",
                "mask": f"masks/{id_}.tif",
                "split": "test",
                "ignored_frac": float((mask_r == IGNORE).mean()),
            }
        )
        log.info("prepared %s", id_)
    table = pd.DataFrame(rows, columns=MANIFEST_COLUMNS)
    root.mkdir(parents=True, exist_ok=True)
    table.to_csv(manifest, index=False, lineterminator="\n")
    return table


def download(workers: int = 16, verify: bool = False, force: bool = False) -> pd.DataFrame:
    """Download the test split, then resample it. Returns the download manifest."""
    sess = http_session(workers)
    files = _with_sizes(_list_files(sess), sess, workers)
    manifest = results_dir() / "data" / "manifest_massachusetts.csv"
    table = mirror(files, raw_dir(), lambda f: f.key, manifest, workers, verify=verify, force=force)
    prepare(force=force)
    return table
