"""Tests for orx.layer_metrics: flat classes, frequencies, instance counts, and pooled scores."""

import numpy as np
import pandas as pd
import pytest
import rasterio
import torch

from orx import layer_metrics as lm
from orx.markings import flat_target

pytestmark = pytest.mark.filterwarnings("ignore::rasterio.errors.NotGeoreferencedWarning")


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
    return path


def scene():
    """A 5-layer tile with a lane line, a crossing, a stop line, and an arrow on a road."""
    t = np.zeros((5, 64, 64), np.uint8)
    t[0, 10:54, :] = 1
    t[1, 30:32, 2:62] = 1
    t[2, 12:24, 40:52] = 1
    t[3, 40:44, 4:20] = 1
    t[4, 14:24, 8:16] = 1
    return t


def test_flat_classes_matches_torch_twin():
    rng = np.random.default_rng(0)
    t = rng.choice([0, 1, 255], size=(5, 40, 40), p=[0.4, 0.3, 0.3]).astype(np.uint8)
    got = lm.flat_classes(t)
    want = flat_target(torch.from_numpy(t)[None])[0].numpy()
    assert got.dtype == np.uint8
    assert np.array_equal(got, want)


def test_flat_classes_precedence_and_ignore():
    t = np.zeros((5, 1, 6), np.uint8)
    t[0, 0, :] = 1  # surface everywhere
    t[2, 0, 1:] = 1  # crossing
    t[1, 0, 2:] = 1  # line over crossing
    t[3, 0, 3:] = 1  # stop over line
    t[4, 0, 4] = 1  # arrow over stop
    assert lm.flat_classes(t)[0].tolist() == [1, 3, 2, 4, 5, 4]
    u = np.zeros((5, 1, 3), np.uint8)
    u[0] = 1
    u[3, 0, 0] = 255  # unknown stop: ignored
    u[4, 0, 1] = 255  # unknown arrow: ignored
    u[4, 0, 2] = 1
    u[3, 0, 2] = 255  # a positive arrow decides before the unknown stop is reached
    assert lm.flat_classes(u)[0].tolist() == [255, 255, 5]
    lower = np.zeros((5, 1, 1), np.uint8)
    lower[0] = 1
    lower[1] = 255  # unknown line, nothing above it positive
    assert lm.flat_classes(lower)[0, 0] == 255


def blob(shape, y, x, h, w):
    m = np.zeros(shape, bool)
    m[y : y + h, x : x + w] = True
    return m


def test_instance_counts_single_match():
    gt = blob((60, 60), 10, 10, 10, 10)
    pred = blob((60, 60), 11, 11, 10, 10)
    valid = np.ones_like(gt)
    assert lm.instance_counts(pred, gt, valid, 0) == {"inst_tp": 1, "inst_fp": 0, "inst_fn": 0}


def test_instance_counts_split_prediction():
    gt = blob((60, 60), 10, 10, 10, 20)
    valid = np.ones_like(gt)
    pred = np.zeros_like(gt)
    pred[10:20, 10:20] = True  # 100 of 200 pixels: IoU 0.5 matches
    pred[10:20, 22:30] = True  # the other half finds the first part already matched
    out = lm.instance_counts(pred, gt, valid, 0)
    assert out == {"inst_tp": 1, "inst_fp": 1, "inst_fn": 0}
    pred2 = np.zeros_like(gt)
    pred2[10:20, 10:16] = True  # 60 of 200 pixels: IoU 0.3, no match
    pred2[10:20, 24:30] = True
    out = lm.instance_counts(pred2, gt, valid, 0)
    assert out == {"inst_tp": 0, "inst_fp": 2, "inst_fn": 1}


def test_instance_counts_drops_prediction_on_unlabelled_pixels():
    gt = np.zeros((60, 60), bool)
    pred = blob((60, 60), 10, 10, 10, 10)
    valid = np.ones_like(gt)
    valid[10:20, 10:16] = False  # 60 % of the prediction has no label
    assert lm.instance_counts(pred, gt, valid, 0) == {"inst_tp": 0, "inst_fp": 0, "inst_fn": 0}
    valid[:] = True
    valid[10:20, 10:14] = False  # 40 %: kept
    assert lm.instance_counts(pred, gt, valid, 0)["inst_fp"] == 1


def test_instance_counts_ignores_small_components():
    small = blob((60, 60), 5, 5, 4, 4)
    big = blob((60, 60), 30, 30, 5, 5)
    assert small.sum() < lm.MIN_INSTANCE_PX <= big.sum()
    valid = np.ones_like(small)
    out = lm.instance_counts(small | big, big, valid, 0)
    assert out == {"inst_tp": 1, "inst_fp": 0, "inst_fn": 0}
    assert lm.instance_counts(small, small, valid, 0) == {
        "inst_tp": 0,
        "inst_fp": 0,
        "inst_fn": 0,
    }


def test_instance_closing_joins_teeth():
    gt = np.zeros((40, 60), bool)
    gt[10:30, 10:18] = True
    gt[10:30, 24:32] = True  # 6 px gap
    valid = np.ones_like(gt)
    assert lm.instance_counts(gt, gt, valid, 0)["inst_tp"] == 2
    joined = lm.instance_counts(gt, gt, valid, lm.INSTANCE_LAYERS[3])
    assert joined == {"inst_tp": 1, "inst_fp": 0, "inst_fn": 0}
    bar = np.zeros_like(gt)
    bar[10:30, 10:32] = True  # one bar matches the joined teeth
    assert lm.instance_counts(bar, gt, valid, 3)["inst_tp"] == 1


def test_layer_tile_metrics_perfect_and_empty(tmp_path):
    t = scene()
    path = write_labels(tmp_path / "t.tif", t)
    shape = t.shape
    perfect = np.packbits(t == 1)
    row = lm.layer_tile_metrics({"id": "a", "mask": str(path), "pred": perfect, "shape": shape})
    empty = np.packbits(np.zeros(shape, bool))
    row0 = lm.layer_tile_metrics({"id": "b", "mask": str(path), "pred": empty, "shape": shape})
    df = pd.DataFrame([row, row0])
    sc = lm.layer_scores(df)
    assert sc.loc[0, "miou"] == 1.0
    assert sc.loc[0, "line_f1_1px"] == 1.0 and sc.loc[0, "line_f1_3px"] == 1.0
    for name in ("crossing", "stop", "arrow"):
        assert sc.loc[0, f"inst_f1_{name}"] == 1.0
        assert sc.loc[1, f"inst_f1_{name}"] == 0.0
    assert sc.loc[1, "miou"] == 0.0
    assert sc.loc[1, "line_f1_1px"] == 0.0
    assert row["surface_valid"] == 64 * 64


def test_layer_tile_metrics_unpads_prediction(tmp_path):
    t = scene()
    path = write_labels(tmp_path / "t.tif", t)
    padded = np.zeros((5, 96, 96), bool)
    padded[:, :64, :64] = t == 1
    task = {"id": "p", "mask": str(path), "pred": np.packbits(padded), "shape": padded.shape}
    sc = lm.layer_scores(pd.DataFrame([lm.layer_tile_metrics(task)]))
    assert sc.loc[0, "miou"] == 1.0


def zero_counts(n=1):
    cols = {"id": [f"t{i}" for i in range(n)]}
    for name in lm.LAYERS:
        for c in ("tp", "fp", "fn"):
            cols[f"{name}_{c}"] = [0] * n
    for tol in lm.LINE_TOLS:
        for c in ("ref_len", "ext_len", "ref_matched", "ext_matched"):
            cols[f"line{tol}_{c}"] = [0] * n
    for k in lm.INSTANCE_LAYERS:
        for c in ("tp", "fp", "fn"):
            cols[f"{lm.LAYERS[k]}_inst_{c}"] = [0] * n
    return pd.DataFrame(cols)


def test_nan_conventions_without_labels_or_predictions():
    df = zero_counts()
    sc = lm.layer_scores(df)
    assert sc.drop(columns="id").isna().all(axis=None)
    s = lm.summarize_layers(df)
    assert s["n_tiles"] == 1
    for key in ("miou", "iou_line", "f1_surface", "line_f1_1px", "inst_f1_stop"):
        assert np.isnan(s[key])


def test_nan_conventions_one_side_empty():
    df = zero_counts()
    df["line1_ref_len"] = 10  # reference present, nothing extracted
    df["stop_inst_fn"] = 2
    df["surface_fn"] = 5
    sc = lm.layer_scores(df)
    assert sc.loc[0, "line_f1_1px"] == 0.0
    assert sc.loc[0, "inst_f1_stop"] == 0.0
    assert sc.loc[0, "iou_surface"] == 0.0
    assert np.isnan(sc.loc[0, "inst_f1_arrow"])
    assert sc.loc[0, "miou"] == 0.0  # the mean skips NaN layers
    s = lm.summarize_layers(df)
    assert s["line_f1_1px"] == 0.0 and s["inst_f1_stop"] == 0.0 and s["miou"] == 0.0


def test_miou_labeled_skips_spurious_layers():
    df = zero_counts()
    df["surface_tp"], df["surface_fn"] = 3, 1  # IoU 0.75
    df["crossing_fp"] = 4  # a predicted crossing without a labeled one has an IoU of 0
    sc = lm.layer_scores(df)
    assert sc.loc[0, "miou"] == pytest.approx(0.375)
    assert sc.loc[0, "miou_labeled"] == pytest.approx(0.75)


def test_summarize_pools_counts_over_tiles():
    df = zero_counts(2)
    df["surface_tp"] = [10, 0]
    df["surface_fp"] = [0, 10]
    df["surface_fn"] = [0, 10]
    s = lm.summarize_layers(df)
    assert s["iou_surface"] == pytest.approx(10 / 30)
    assert s["f1_surface"] == pytest.approx(20 / 40)
    assert s["miou"] == pytest.approx(10 / 30)
    assert s["miou_tile_mean"] == pytest.approx(0.5)


def test_frequency_table_weights(tmp_path):
    t = scene()
    t[3, :, :] = 255  # stop layer unlabelled
    paths = [write_labels(tmp_path / f"t{i}.tif", t) for i in range(2)]
    tab = lm.frequency_table(paths, workers=1)
    assert len(tab) == len(lm.LAYERS) + len(lm.FLAT_CLASSES)
    layer = tab[tab.kind == "layer"].set_index("name")
    assert layer.loc["surface", "pixels"] == 2 * (t[0] == 1).sum()
    assert layer.loc["stop", "labelled"] == 0
    assert layer.loc["stop", "frequency"] == 0.0
    f = layer["frequency"].to_numpy()
    want = np.clip(np.median(f) / np.maximum(f, 1e-12), 0.1, 10.0)
    assert np.allclose(layer["weight"], want)
    assert layer.loc["stop", "weight"] == 10.0
    flat = tab[tab.kind == "flat"]
    f = flat["frequency"].to_numpy()
    assert f.sum() == pytest.approx(1.0)
    assert np.allclose(flat["weight"], np.clip(np.median(f) / np.maximum(f, 1e-12), 0.1, 10.0))
    assert flat["weight"].between(0.1, 10).all()
