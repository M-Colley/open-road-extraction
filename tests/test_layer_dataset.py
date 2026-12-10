"""Tests for orx.data.layer_dataset: label downsampling, crops, scaling, padding, and mixing."""

import cv2
import numpy as np
import pandas as pd
import pytest
import rasterio
import torch
from omegaconf import OmegaConf

from orx.config import load_config
from orx.data import layer_dataset as ld

pytestmark = pytest.mark.filterwarnings("ignore::rasterio.errors.NotGeoreferencedWarning")

MEAN, STD = [0.5, 0.5, 0.5], [0.25, 0.25, 0.25]


def write_labels(path, stack):
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=stack.shape[1],
        width=stack.shape[2],
        count=stack.shape[0],
        dtype="uint8",
    ) as dst:
        dst.write(stack)


def write_scene(root, name, h, w, seed=0):
    """A random JPEG and a label stack whose surface band is 1 on the left half."""
    rng = np.random.default_rng(seed)
    (root / "images").mkdir(parents=True, exist_ok=True)
    (root / "labels").mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(root / "images" / f"{name}.jpg"), rng.integers(0, 255, (h, w, 3), np.uint8))
    lab = np.zeros((5, h, w), np.uint8)
    lab[0, :, : w // 2] = 1
    write_labels(root / "labels" / f"{name}.tif", lab)
    return {"id": name, "image": f"images/{name}.jpg", "mask": f"labels/{name}.tif"}


def make_root(tmp_path, n=3, h=96, w=96, splits=("train", "train", "val"), name="src"):
    root = tmp_path / name
    rows = [{**write_scene(root, f"s{i}", h, w, i), "split": splits[i]} for i in range(n)]
    pd.DataFrame(rows).to_csv(root / "manifest.csv", index=False)
    return root


def dataset(root, crop=None, scale=1.0, pad=32, split=None):
    rows = pd.read_csv(root / "manifest.csv")
    if split:
        rows = rows[rows["split"] == split]
    return ld.LayerDataset(rows, root, MEAN, STD, crop=crop, pad_multiple=pad, scale=scale)


def test_downsample_layers_rules():
    m = np.zeros((5, 4, 4), np.uint8)
    m[:, :2, :2] = 255  # block (0, 0) fully unlabelled
    m[:, 2:, :2] = 255  # block (1, 0): 3 of 4 pixels unlabelled
    m[:, 2, 0] = 0
    m[:, 3, 0] = 0
    m[:, 2, 1] = 0  # labelled: 3 of 4 pixels
    m[:, 3, 1] = 255
    # block (0, 1): one painted pixel of four
    m[:, 0, 2] = 1
    # block (1, 1): two painted pixels of four
    m[:, 2, 2:] = 1
    out = ld.downsample_layers(m, (2, 2))
    assert out.shape == (5, 2, 2) and out.dtype == np.uint8
    assert (out[:, 0, 0] == 255).all()  # no label
    assert (out[:, 1, 0] == 0).all()  # 3 of 4 labelled, no paint
    # One painted pixel in four: thin layers 1, 3, 4 are positive, majority layers are not.
    assert out[:, 0, 1].tolist() == [0, 1, 0, 1, 1]
    # Two of four: exactly half, positive in every layer.
    assert (out[:, 1, 1] == 1).all()


def test_downsample_majority_uses_labelled_area():
    m = np.zeros((5, 2, 2), np.uint8)
    m[0, 0, 0] = 1
    m[0, 1, :] = 255  # 2 labelled pixels, 1 positive: 0.25 >= 0.5 * 0.5
    out = ld.downsample_layers(m, (1, 1))
    assert out[0, 0, 0] == 1
    assert out[2, 0, 0] == 0


def test_resize_rgb_area():
    img = np.zeros((3, 4, 4), np.uint8)
    img[:, :2, :2] = 200
    out = ld.resize_rgb(img, (2, 2))
    assert out.shape == (3, 2, 2) and out.dtype == np.uint8
    assert (out[:, 0, 0] == 200).all() and (out[:, 1, 1] == 0).all()
    assert ld.resize_rgb(img, (3, 2)).shape == (3, 2, 3)


def test_train_crop(tmp_path):
    root = make_root(tmp_path)
    ds = dataset(root, crop=32, split="train")
    assert len(ds) == 2
    item = ds[0]
    assert item["image"].shape == (3, 32, 32) and item["image"].dtype == torch.float32
    assert item["mask"].shape == (5, 32, 32) and item["mask"].dtype == torch.uint8
    assert item["height"] == item["width"] == item["src_height"] == item["src_width"] == 32
    assert item["id"] == "s0"
    assert item["image"].min() >= (0 - 0.5) / 0.25 - 1e-4


def test_train_crop_is_random_window_of_the_labels(tmp_path):
    root = make_root(tmp_path)
    ds = dataset(root, crop=32, split="train")
    torch.manual_seed(0)
    cols = {int(ds[0]["mask"][0].sum(0).nonzero().numel()) for _ in range(30)}
    assert len(cols) > 1  # the surface edge at x=48 falls inside some windows only


def test_train_scale_halves_resolution(tmp_path):
    root = make_root(tmp_path, h=128, w=128)
    ds = dataset(root, crop=32, scale=2.0, split="train")
    item = ds[0]
    assert item["image"].shape == (3, 32, 32) and item["mask"].shape == (5, 32, 32)
    assert item["src_height"] == item["src_width"] == 64  # twice the ground
    assert item["height"] == item["width"] == 32


def test_train_scale_on_tile_equal_to_source_window(tmp_path):
    root = make_root(tmp_path, h=64, w=64)
    item = dataset(root, crop=32, scale=2.0, split="train")[0]
    raw = ld.read_rgb(root / "images" / "s0.jpg")
    want = ld.resize_rgb(raw, (32, 32)).astype(np.float32) / 255
    got = item["image"].numpy() * 0.25 + 0.5
    assert np.allclose(got, want, atol=1e-2)
    lab = ld.read_layers(root / "labels" / "s0.tif")
    assert np.array_equal(item["mask"].numpy(), ld.downsample_layers(lab, (32, 32)))


def test_train_pads_small_tile_with_ignore(tmp_path):
    root = make_root(tmp_path, h=24, w=40)
    item = dataset(root, crop=32, split="train")[0]
    assert item["image"].shape == (3, 32, 32)
    assert (item["mask"][:, 24:, :] == 255).all()
    assert (item["mask"][:, :24, :32] != 255).all()
    assert item["src_height"] == 24 and item["src_width"] == 32


def test_eval_pads_to_multiple(tmp_path):
    root = make_root(tmp_path, h=50, w=70)
    item = dataset(root, pad=32, split="val")[0]
    assert item["image"].shape == (3, 64, 96) and item["mask"].shape == (5, 64, 96)
    assert (item["mask"][:, 50:, :] == 255).all() and (item["mask"][:, :, 70:] == 255).all()
    assert (item["mask"][:, :50, :70] != 255).all()
    assert (item["image"][:, 50:, :] == (0 - 0.5) / 0.25).all()
    assert (item["height"], item["width"]) == (50, 70)
    assert (item["src_height"], item["src_width"]) == (50, 70)


def test_eval_no_pad_when_multiple(tmp_path):
    root = make_root(tmp_path, h=64, w=64)
    item = dataset(root, pad=32, split="val")[0]
    assert item["image"].shape == (3, 64, 64) and not (item["mask"] == 255).any()


def test_eval_scale_reports_both_sizes(tmp_path):
    root = make_root(tmp_path, h=64, w=96)
    item = dataset(root, scale=2.0, pad=32, split="val")[0]
    assert (item["height"], item["width"]) == (32, 48)
    assert (item["src_height"], item["src_width"]) == (64, 96)
    assert item["image"].shape == (3, 32, 64) and item["mask"].shape == (5, 32, 64)
    assert (item["mask"][:, :, 48:] == 255).all()


def test_mixed_batch_sampler():
    s = ld.MixedBatchSampler([5, 3, 4], [2, 1, 1], 7)
    assert len(s) == 7
    batches = list(s)
    assert len(batches) == 7
    for b in batches:
        assert len(b) == 4
        assert all(0 <= i < 5 for i in b[:2])
        assert 5 <= b[2] < 8
        assert 8 <= b[3] < 12
    torch.manual_seed(1)
    a = list(s)
    torch.manual_seed(1)
    assert a == list(s)


def test_mixed_sampler_with_concat_dataset(tmp_path):
    a = dataset(make_root(tmp_path, name="a"), crop=32, split="train")
    b = dataset(make_root(tmp_path, name="b"), crop=32, split="train")
    cat = torch.utils.data.ConcatDataset([a, b])
    sampler = ld.MixedBatchSampler([len(a), len(b)], [3, 1], 2)
    loader = torch.utils.data.DataLoader(cat, batch_sampler=sampler, num_workers=0)
    batches = list(loader)
    assert len(batches) == 2 and batches[0]["image"].shape == (4, 3, 32, 32)


def cfg_for(root, **over):
    o = [f"data.root={root.as_posix()}", "data.manifest=manifest.csv", "data.crop=32"]
    o += ["model.encoder=resnet18", "model.weights=null", "data.sampling.class_uniform=0"]
    o += [f"{k}={v}" for k, v in over.items()]
    return load_config("b_layers_real", o)


def test_model_scale(tmp_path):
    cfg = cfg_for(tmp_path)
    assert ld.model_scale(cfg) == 1.0
    cfg.data.model_gsd_m = 2 * float(cfg.data.gsd_m)
    assert ld.model_scale(cfg) == pytest.approx(2.0)


def test_train_dataset_and_manifest_table(tmp_path):
    root = make_root(tmp_path)
    cfg = cfg_for(root)
    ds = ld.train_dataset(cfg)
    assert isinstance(ds, ld.LayerDataset) and len(ds) == 2 and ds.crop == 32
    table = ld.manifest_table(cfg)
    assert table["split"].tolist() == ["train", "train", "val"]
    assert table["source"].nunique() == 1
    cfg.data.train_sources = [
        {"root": str(root), "manifest": "manifest.csv"},
        {"root": str(root), "manifest": "manifest.csv", "split": "val"},
    ]
    ds2 = ld.train_dataset(cfg)
    assert isinstance(ds2, torch.utils.data.ConcatDataset)
    assert [len(d) for d in ds2.datasets] == [2, 1]
    assert len(ld.manifest_table(cfg)) == 2 + 1 + 1


def test_empty_split_raises(tmp_path):
    root = make_root(tmp_path, splits=("train", "train", "train"))
    cfg = cfg_for(root)
    with pytest.raises(ValueError, match="no rows"):
        ld.manifest_table(cfg)
    with pytest.raises(ValueError, match="test"):
        ld.split_dataset(cfg, "test")


def point_root(tmp_path, h=128, w=128, y=100, x=20):
    """One scene whose only positive label is a single line pixel at (y, x)."""
    root = tmp_path / "pt"
    write_scene(root, "s0", h, w)
    lab = np.zeros((5, h, w), np.uint8)
    lab[1, y, x] = 1
    write_labels(root / "labels" / "s0.tif", lab)
    pd.DataFrame(
        [{"id": "s0", "image": "images/s0.jpg", "mask": "labels/s0.tif", "split": "train"}]
    ).to_csv(root / "manifest.csv", index=False)
    cen = pd.DataFrame({"id": ["s0"], "layer": [1], "y": [y], "x": [x]})
    return root, cen


def test_crop_start_bounds():
    torch.manual_seed(0)
    assert {ld.crop_start(100, 32) for _ in range(200)} <= set(range(0, 69))
    assert ld.crop_start(32, 32) == 0
    starts = {ld.crop_start(100, 32, 50) for _ in range(200)}
    assert starts <= set(range(26, 43))  # the centre stays in the middle half of the crop
    assert all(8 <= 50 - s <= 24 for s in starts)
    assert ld.crop_start(100, 32, 0) == 0  # clamped at the borders
    assert ld.crop_start(100, 32, 99) == 68
    assert ld.crop_start(100, 32, 5) in range(0, 69)


def test_class_uniform_centres_crops_on_centroid(tmp_path):
    root, cen = point_root(tmp_path)
    rows = pd.read_csv(root / "manifest.csv")
    kw = {"crop": 32, "centroids": cen}
    always = ld.LayerDataset(rows, root, MEAN, STD, class_uniform=1.0, **kw)
    torch.manual_seed(0)
    assert all(always[0]["mask"][1].sum() == 1 for _ in range(40))
    never = ld.LayerDataset(rows, root, MEAN, STD, class_uniform=0.0, **kw)
    torch.manual_seed(0)
    hits = sum(int(never[0]["mask"][1].sum()) for _ in range(60))
    assert hits < 60  # uniform crops of 32 px miss a single pixel in a 128 px scene
    evaluation = ld.LayerDataset(rows, root, MEAN, STD, crop=None, centroids=cen, class_uniform=1.0)
    assert evaluation.class_uniform == 0.0 and evaluation[0]["mask"].shape[-2:] == (128, 128)


def test_class_uniform_without_centroids_is_uniform(tmp_path):
    root = make_root(tmp_path)
    rows = pd.read_csv(root / "manifest.csv")
    ds = ld.LayerDataset(rows, root, MEAN, STD, crop=32, class_uniform=1.0)
    assert ds.point_layers == [] and ds[0]["image"].shape == (3, 32, 32)


def test_dataset_reads_centroids_csv(tmp_path):
    root, cen = point_root(tmp_path)
    cen.to_csv(root / "centroids.csv", index=False)
    cfg = cfg_for(root)
    cfg.data.sampling.class_uniform = 1.0
    ds = ld.train_dataset(cfg)
    torch.manual_seed(0)
    assert ds.point_layers == [1] and (ds[0]["mask"][1] == 1).sum() == 1
    cfg.data.sampling.class_uniform = 0.0
    assert ld.train_dataset(cfg).point_layers == []


def test_missing_centroids_csv(tmp_path):
    root = make_root(tmp_path)
    cfg = cfg_for(root)
    cfg.data.sampling.class_uniform = 0.5
    with pytest.raises(FileNotFoundError, match="centroids"):
        ld.train_dataset(cfg)
    other = make_root(tmp_path, name="other")  # a source that is not data.root needs no file
    cfg.data.train_sources = [{"root": str(other), "manifest": "manifest.csv"}]
    assert ld.train_dataset(cfg).point_layers == []
    assert ld.split_dataset(cfg, "val").class_uniform == 0.0


def fingerprint_cfg(root):
    return OmegaConf.create({"data": {"root": root.as_posix(), "manifest": "manifest.csv"}})


def test_label_fingerprint(tmp_path):
    root = make_root(tmp_path, n=4, splits=("train", "val", "val", "train"))
    cfg = fingerprint_cfg(root)
    val = ld.label_fingerprint(cfg, "val")
    assert len(val) == 16 and int(val, 16) >= 0
    assert ld.label_fingerprint(cfg, "val") == val
    assert ld.label_fingerprint(cfg, "train") != val
    lab = np.zeros((5, 96, 96), np.uint8)
    lab[1, :10] = 1
    write_labels(root / "labels" / "s2.tif", lab)
    assert ld.label_fingerprint(cfg, "val") != val
    assert ld.label_fingerprint(cfg, "train") == ld.label_fingerprint(cfg, "train")
