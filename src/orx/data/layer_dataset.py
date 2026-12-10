"""Track B datasets: RGB tiles with a five-band layer stack (0, 1, or 255 per band).

Manifest columns: `id`, `image`, `mask`, `split`, with paths relative to the source root. Training
draws random `crop` windows. Evaluation returns full tiles padded to `pad_multiple`. Training can
mix several sources (real blocks and synthetic scenes): `data.train_sources` lists them, and
`data.mix` gives the number of samples of each source in every batch.

Class-uniform sampling (Zhu et al., CVPR 2019) counters the rarity of markings in the real blocks.
With probability `data.sampling.class_uniform`, a training sample picks a marking layer uniformly,
then one of its points uniformly from `centroids.csv` of the source (`orx labels --dataset nl`),
and crops so that the point lies in the middle half of the crop. Otherwise the crop is a uniform
window of the sampled block. Sources without `centroids.csv`, such as the synthetic scenes, use
uniform windows only.

`data.model_gsd_m` (E-B4) feeds the model a coarser GSD than the stored one. Training crops cover
the same ground as `crop` pixels at the model GSD and are resampled to `crop` pixels. Images use
area interpolation. A coarse label pixel is unknown when less than half of its area has a label.
Otherwise surface and crossing take the majority of the labelled area, and the thin layers (line,
stop, arrow) are positive when any paint falls inside the pixel, so thin lines stay connected.
"""

from __future__ import annotations

import hashlib
import warnings
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import rasterio
import torch
from omegaconf import DictConfig
from rasterio.errors import NotGeoreferencedWarning
from rasterio.windows import Window
from torch.utils.data import ConcatDataset, Dataset, Sampler
from torchvision import tv_tensors
from torchvision.transforms.v2 import functional as TF

from orx.data.dataset import READ_ENV, build_augment
from orx.paths import data_dir

TASKS = ("layers", "flat")
THIN_LAYERS = (1, 3, 4)


def read_rgb(path: Path) -> np.ndarray:
    """(3, H, W) uint8. OpenCV decodes JPEG and PNG faster than GDAL."""
    if path.suffix.lower() in (".jpg", ".jpeg", ".png"):
        img = cv2.imread(str(path), cv2.IMREAD_COLOR_RGB)
        if img is None:
            raise OSError(f"cannot read {path}")
        return np.ascontiguousarray(img.transpose(2, 0, 1))
    with rasterio.Env(**READ_ENV), rasterio.open(path) as src:
        return src.read((1, 2, 3))


def read_layers(path: Path, window: Window | None = None) -> np.ndarray:
    with warnings.catch_warnings(), rasterio.Env(**READ_ENV):
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        with rasterio.open(path) as src:
            return src.read(window=window)


def resize_rgb(img: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """(3, H, W) uint8 to (3, h, w) with area interpolation; `size` is (w, h)."""
    hwc = np.ascontiguousarray(img.transpose(1, 2, 0))
    out = cv2.resize(hwc, size, interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(out.transpose(2, 0, 1))


def downsample_layers(mask: np.ndarray, size: tuple[int, int], ignore: int = 255) -> np.ndarray:
    """(5, H, W) labels to (5, h, w) at a coarser GSD (see the module docstring)."""
    out = np.empty((mask.shape[0], size[1], size[0]), np.uint8)
    for k, m in enumerate(mask):
        valid = cv2.resize((m != ignore).astype(np.float32), size, interpolation=cv2.INTER_AREA)
        pos = cv2.resize((m == 1).astype(np.float32), size, interpolation=cv2.INTER_AREA)
        hit = pos > 1e-6 if k in THIN_LAYERS else pos >= 0.5 * valid
        out[k] = np.where(valid < 0.5, ignore, hit.astype(np.uint8))
    return out


def crop_start(size: int, crop: int, center: int | None = None) -> int:
    """Random start of a crop along one axis. With `center`, the center lies in the middle half
    of the crop where the image allows it."""
    lo, hi = 0, size - crop
    if center is not None:
        lo, hi = max(lo, center - 3 * crop // 4), min(hi, center - crop // 4)
        if lo > hi:
            lo = hi = min(max(center - crop // 2, 0), size - crop)
    return int(torch.randint(lo, hi + 1, ()))


class LayerDataset(Dataset):
    """Random crops for training (`crop` set) or padded full tiles for evaluation.

    `scale` is the model GSD over the stored GSD. Items report the model-resolution size
    (`height`, `width`) and the stored size (`src_height`, `src_width`). `centroids` (columns
    `id`, `layer`, `y`, `x`) and `class_uniform` set class-uniform sampling (module docstring).
    """

    def __init__(
        self,
        rows: pd.DataFrame,
        root: Path,
        mean: list[float],
        std: list[float],
        crop: int | None = None,
        augment=None,
        ignore_index: int = 255,
        pad_multiple: int = 32,
        scale: float = 1.0,
        centroids: pd.DataFrame | None = None,
        class_uniform: float = 0.0,
    ):
        self.rows = rows.reset_index(drop=True)
        self.root, self.mean, self.std = Path(root), list(mean), list(std)
        self.crop, self.augment = crop, augment
        self.ignore_index, self.pad_multiple = ignore_index, pad_multiple
        self.scale = float(scale)
        self.class_uniform = float(class_uniform) if crop else 0.0
        self.points: dict[int, np.ndarray] = {}
        if centroids is not None and self.class_uniform > 0:
            row = pd.Series(np.arange(len(self.rows)), index=self.rows["id"].astype(str))
            c = centroids[centroids["id"].astype(str).isin(row.index)]
            for k, g in c.groupby("layer"):
                idx = row[g["id"].astype(str)].to_numpy()
                self.points[int(k)] = np.column_stack([idx, g["y"], g["x"]]).astype(np.int64)
        self.point_layers = sorted(self.points)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> dict:
        center = (None, None)
        if self.point_layers and float(torch.rand(())) < self.class_uniform:
            k = self.point_layers[int(torch.randint(len(self.point_layers), ()))]
            pts = self.points[k]
            i, cy, cx = (int(v) for v in pts[int(torch.randint(len(pts), ()))])
            center = (cy, cx)
        r = self.rows.iloc[i]
        img = read_rgb(self.root / r["image"])
        h, w = img.shape[-2:]
        src = round(self.crop * self.scale) if self.crop else None
        if src and (h > src or w > src):
            ch, cw = min(src, h), min(src, w)
            y, x = crop_start(h, ch, center[0]), crop_start(w, cw, center[1])
            img = img[:, y : y + ch, x : x + cw]
            mask = read_layers(self.root / r["mask"], Window(x, y, cw, ch))
        else:
            mask = read_layers(self.root / r["mask"])
        src_h, src_w = img.shape[-2:]
        if self.scale != 1.0:
            size = (round(src_w / self.scale), round(src_h / self.scale))
            img = resize_rgb(img, size)
            mask = downsample_layers(mask, size, self.ignore_index)
        img_t = tv_tensors.Image(torch.from_numpy(np.ascontiguousarray(img)))
        mask_t = tv_tensors.Mask(torch.from_numpy(mask))
        th, tw = img_t.shape[-2:]
        if self.crop is None:
            ph, pw = -th % self.pad_multiple, -tw % self.pad_multiple
            if ph or pw:
                img_t = TF.pad(img_t, [0, 0, pw, ph], fill=0)
                mask_t = TF.pad(mask_t, [0, 0, pw, ph], fill=self.ignore_index)
        elif th < self.crop or tw < self.crop:
            img_t = TF.pad(img_t, [0, 0, self.crop - tw, self.crop - th], fill=0)
            mask_t = TF.pad(mask_t, [0, 0, self.crop - tw, self.crop - th], fill=self.ignore_index)
        if self.augment is not None:
            img_t, mask_t = self.augment(img_t, mask_t)
        x = TF.normalize(TF.to_dtype(img_t, torch.float32, scale=True), self.mean, self.std)
        return {
            "image": x.as_subclass(torch.Tensor),
            "mask": mask_t.as_subclass(torch.Tensor),
            "id": str(r["id"]),
            "height": th,
            "width": tw,
            "src_height": src_h,
            "src_width": src_w,
        }


def _source_root(src: DictConfig) -> Path:
    root = Path(src.root)
    return root if root.is_absolute() else data_dir() / root


def _rows(src: DictConfig, split: str) -> pd.DataFrame:
    rows = pd.read_csv(_source_root(src) / src.manifest)
    rows = rows[rows["split"] == split]
    if rows.empty:
        raise ValueError(f"{src.root}/{src.manifest} has no rows for split '{split}'")
    return rows


def label_fingerprint(cfg: DictConfig, split: str) -> str:
    """Hash of the ids and label files of `split`. An evaluation on a data config with
    `fingerprint: true` stores it, so that changed labels (the gold set T1) recompute it."""
    src = DictConfig({"root": cfg.data.root, "manifest": cfg.data.manifest})
    rows, root = _rows(src, split), _source_root(src)
    h = hashlib.sha256()
    for tid, mask in sorted(zip(rows["id"].astype(str), rows["mask"], strict=True)):
        h.update(f"{tid}\0{mask}\0".encode())
        h.update(hashlib.sha256((root / mask).read_bytes()).digest())
    return h.hexdigest()[:16]


def model_scale(cfg: DictConfig) -> float:
    """`data.model_gsd_m` over the stored `data.gsd_m`; 1 without a model GSD."""
    gsd = cfg.data.get("model_gsd_m")
    return float(gsd) / float(cfg.data.gsd_m) if gsd else 1.0


def _dataset(
    cfg: DictConfig, src: DictConfig, split: str, train: bool, scale: float | None = None
) -> LayerDataset:
    ignore = cfg.data.ignore_index
    sampling = cfg.data.get("sampling") or {}
    p = float(sampling.get("class_uniform", 0.0)) if train else 0.0
    centroids = None
    if p > 0:
        path = _source_root(src) / "centroids.csv"
        if path.is_file():
            centroids = pd.read_csv(path, dtype={"id": str})
        elif str(src.root) == str(cfg.data.root):
            raise FileNotFoundError(f"{path} is missing: run `orx labels --dataset nl`")
    return LayerDataset(
        _rows(src, split),
        _source_root(src),
        mean=cfg.model.mean,
        std=cfg.model.std,
        crop=cfg.data.crop if train else None,
        augment=build_augment(cfg.augment, ignore) if train else None,
        ignore_index=ignore,
        pad_multiple=cfg.eval.pad_multiple,
        scale=model_scale(cfg) if scale is None else scale,
        centroids=centroids,
        class_uniform=p,
    )


def train_sources(cfg: DictConfig) -> list[DictConfig]:
    """`data.train_sources`, or the data root and manifest of the config."""
    srcs = cfg.data.get("train_sources")
    if srcs:
        return list(srcs)
    return [DictConfig({"root": cfg.data.root, "manifest": cfg.data.manifest})]


def train_dataset(cfg: DictConfig) -> Dataset:
    parts = [_dataset(cfg, s, s.get("split", "train"), True) for s in train_sources(cfg)]
    return parts[0] if len(parts) == 1 else ConcatDataset(parts)


def manifest_table(cfg: DictConfig) -> pd.DataFrame:
    """Rows of the training sources and the validation split: the identity of a run's data."""
    val = DictConfig({"root": cfg.data.root, "manifest": cfg.data.manifest})
    parts = [
        _rows(s, s.get("split", "train")).assign(source=str(s.root)) for s in train_sources(cfg)
    ]
    parts.append(_rows(val, "val").assign(source=str(val.root)))
    return pd.concat(parts, ignore_index=True)


def split_dataset(
    cfg: DictConfig, split: str, train: bool = False, scale: float | None = None
) -> LayerDataset:
    """`split` of the config's own data root and manifest (validation and test blocks)."""
    src = DictConfig({"root": cfg.data.root, "manifest": cfg.data.manifest})
    return _dataset(cfg, src, split, train, scale)


class MixedBatchSampler(Sampler):
    """Batches with a fixed number of samples from each part of a ConcatDataset.

    `per_batch[i]` indices come from part i, drawn uniformly with replacement. As in
    `RandomSampler`, each pass draws its generator seed from the global torch RNG, which
    `lightning.seed_everything` sets per run.
    """

    def __init__(self, sizes: list[int], per_batch: list[int], n_batches: int):
        self.sizes, self.per_batch, self.n_batches = list(sizes), list(per_batch), n_batches
        self.offsets = np.cumsum([0, *self.sizes[:-1]])

    def __len__(self) -> int:
        return self.n_batches

    def __iter__(self):
        g = torch.Generator().manual_seed(int(torch.empty((), dtype=torch.int64).random_()))
        for _ in range(self.n_batches):
            batch = []
            for off, size, k in zip(self.offsets, self.sizes, self.per_batch, strict=True):
                batch += (int(off) + torch.randint(0, size, (k,), generator=g)).tolist()
            yield batch
