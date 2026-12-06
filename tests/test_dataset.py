import pandas as pd
import torch
from torchvision import tv_tensors

from orx.config import load_config
from orx.data import synth_roads
from orx.data.dataset import (
    RandomTranspose,
    TileDataset,
    build_augment,
    pad_collate,
    read_raster,
)

IGN = 255


def _dataset(root, train, **kw):
    cfg = load_config("smoke")
    rows = pd.read_csv(root / "manifest.csv")
    return TileDataset(
        rows,
        root,
        cfg.model.mean,
        cfg.model.std,
        crop=64 if train else None,
        augment=build_augment(cfg.augment, IGN) if train else None,
        ignore_index=IGN,
        **kw,
    )


def test_make_dataset_manifest(tmp_path):
    manifest = synth_roads.make_dataset(tmp_path, size=64)
    df = pd.read_csv(manifest)
    assert df.split.value_counts().to_dict() == {"train": 16, "val": 4, "test": 4}
    assert all((tmp_path / p).is_file() for p in [*df.image, *df["mask"]])


def test_make_dataset_deterministic(tmp_path):
    counts = {"train": 2, "val": 1, "test": 1}
    ma = synth_roads.make_dataset(tmp_path / "a", counts, size=64, seed=3)
    mb = synth_roads.make_dataset(tmp_path / "b", counts, size=64, seed=3)
    rows_a, rows_b = pd.read_csv(ma), pd.read_csv(mb)
    assert rows_a.equals(rows_b)
    for col in ("image", "mask"):
        for pa, pb in zip(rows_a[col], rows_b[col], strict=True):
            assert (read_raster(tmp_path / "a" / pa) == read_raster(tmp_path / "b" / pb)).all()


def test_make_dataset_seed_changes_tiles(tmp_path):
    counts = {"train": 1, "val": 0, "test": 0}
    synth_roads.make_dataset(tmp_path / "a", counts, size=64, seed=1)
    synth_roads.make_dataset(tmp_path / "b", counts, size=64, seed=2)
    a = read_raster(tmp_path / "a/images/train_000.tif")
    b = read_raster(tmp_path / "b/images/train_000.tif")
    assert (a != b).any()


def test_make_dataset_skips_existing(tmp_path):
    counts = {"train": 1, "val": 0, "test": 0}
    synth_roads.make_dataset(tmp_path, counts, size=64)
    tile = tmp_path / "images/train_000.tif"
    mtime = tile.stat().st_mtime_ns
    synth_roads.make_dataset(tmp_path, counts, size=64, seed=99)
    assert tile.stat().st_mtime_ns == mtime


def test_mask_values_binary(tmp_path):
    synth_roads.make_dataset(tmp_path, {"train": 2, "val": 0, "test": 0}, size=64)
    m = read_raster(tmp_path / "masks/train_000.tif")
    assert set(m.flatten().tolist()) <= {0, 1}
    assert m.sum() > 0


def test_read_raster_skips_directory_listing(tmp_path, monkeypatch):
    import rasterio

    from orx.data import dataset

    synth_roads.make_dataset(tmp_path, {"train": 1, "val": 0, "test": 0}, size=64)
    seen = []
    real_open = rasterio.open

    def spy(path, *args, **kw):
        seen.append(rasterio.env.getenv().get("GDAL_DISABLE_READDIR_ON_OPEN"))
        return real_open(path, *args, **kw)

    monkeypatch.setattr(dataset.rasterio, "open", spy)
    assert read_raster(tmp_path / "images/train_000.tif").shape == (3, 64, 64)
    assert seen == ["EMPTY_DIR"]


def test_train_mode_sample(tmp_path):
    synth_roads.make_dataset(tmp_path, size=96)
    ds = _dataset(tmp_path, train=True)
    torch.manual_seed(0)
    for i in range(4):
        s = ds[i]
        assert s["image"].shape == (3, 64, 64)
        assert s["image"].dtype == torch.float32
        assert s["mask"].shape == (1, 64, 64)
        assert set(s["mask"].unique().tolist()) <= {0, 1, IGN}


def test_eval_mode_pads_to_multiple(tmp_path):
    synth_roads.make_dataset(tmp_path, {"train": 0, "val": 1, "test": 0}, size=100)
    s = _dataset(tmp_path, train=False, pad_multiple=32)[0]
    assert s["image"].shape == (3, 128, 128)
    assert s["mask"].shape == (1, 128, 128)
    assert s["height"] == s["width"] == 100
    assert (s["mask"][:, 100:, :] == IGN).all()
    assert (s["mask"][:, :, 100:] == IGN).all()
    assert (s["mask"][:, :100, :100] != IGN).all()


def test_random_transpose_consistent():
    img = tv_tensors.Image(torch.randint(0, 255, (3, 4, 6), dtype=torch.uint8))
    mask = tv_tensors.Mask(torch.randint(0, 2, (1, 4, 6), dtype=torch.uint8))
    out_img, out_mask = RandomTranspose(p=1.0)(img, mask)
    assert out_img.shape == (3, 6, 4)
    assert out_mask.shape == (1, 6, 4)
    assert torch.equal(out_img, img.transpose(-1, -2))
    assert torch.equal(out_mask, mask.transpose(-1, -2))


def test_random_transpose_p0_identity():
    img = tv_tensors.Image(torch.arange(24, dtype=torch.uint8).reshape(1, 4, 6))
    assert torch.equal(RandomTranspose(p=0.0)(img), img)


def _item(h, w, i):
    return {
        "image": torch.ones(3, h, w),
        "mask": torch.ones(1, h, w, dtype=torch.uint8),
        "id": f"t{i}",
        "height": h,
        "width": w,
    }


def test_pad_collate_pads_to_batch_max():
    batch = pad_collate([_item(4, 6, 0), _item(8, 5, 1)], ignore_index=255)
    assert batch["image"].shape == (2, 3, 8, 6)
    assert batch["mask"].shape == (2, 1, 8, 6)
    assert batch["id"] == ["t0", "t1"]
    assert batch["height"].tolist() == [4, 8]
    assert batch["width"].tolist() == [6, 5]
    # image padding is 0, mask padding is ignore_index
    assert (batch["image"][0, :, :4, :6] == 1).all()
    assert (batch["image"][0, :, 4:, :] == 0).all()
    assert (batch["image"][0, :, :, 6:] == 0).all()
    assert (batch["image"][1, :, :, 5:] == 0).all()
    assert (batch["mask"][0, :, :4, :6] == 1).all()
    assert (batch["mask"][0, :, 4:, :] == 255).all()
    assert (batch["mask"][1, :, :, 5:] == 255).all()
    assert (batch["mask"][1, :, :, :5] == 1).all()


def test_pad_collate_custom_ignore_index():
    batch = pad_collate([_item(2, 2, 0), _item(3, 3, 1)], ignore_index=7)
    assert (batch["mask"][0, :, 2:, :] == 7).all()


def test_pad_collate_same_size_unchanged():
    batch = pad_collate([_item(4, 4, 0), _item(4, 4, 1)])
    assert (batch["image"] == 1).all()
    assert (batch["mask"] == 1).all()


def _augment_cfg(**extra):
    from omegaconf import OmegaConf

    base = {
        "hflip": False,
        "vflip": False,
        "transpose": False,
        "affine": {"p": 0.0, "degrees": 0, "translate": 0.0, "scale": [1.0, 1.0]},
        "color": {"p": 1.0, "brightness": 0.2, "contrast": 0.2, "saturation": 0.2, "hue": 0.08},
    }
    return OmegaConf.create(base | extra)


def _has_blur(aug):
    from torchvision.transforms import v2

    def is_blur(o):
        inner = o.transforms[0] if isinstance(o, v2.RandomApply) else o
        return isinstance(inner, v2.GaussianBlur)

    return any(is_blur(o) for o in aug.transforms)


def test_augment_blur_and_color_change_image_not_mask():
    aug = build_augment(_augment_cfg(blur={"p": 1.0, "sigma": [1.0, 1.5]}), 255)
    assert _has_blur(aug)
    torch.manual_seed(0)
    img = tv_tensors.Image(torch.randint(0, 255, (3, 32, 32), dtype=torch.uint8))
    mask = tv_tensors.Mask(torch.randint(0, 2, (1, 32, 32), dtype=torch.uint8))
    out_img, out_mask = aug(img, mask)
    assert torch.equal(out_mask, mask)
    assert not torch.equal(out_img, img)


def test_augment_without_blur_has_no_gaussian_blur():
    assert not _has_blur(build_augment(_augment_cfg(), 255))
